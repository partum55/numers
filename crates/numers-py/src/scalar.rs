//! numers scalars (`numers.float64(1.0)`, defined in `numers/_scalars.py`) and Python numbers as
//! core [`Scalar`]s, and NEP 50: Python `int`/`float`/`complex` are weak, numers scalars strong.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyComplex, PyComplexMethods, PyDict, PyFloat, PyInt, PyString, PyType};

use numers::{Array, Complex, DType, Scalar};

use crate::convert::to_array;
use crate::dtype::{PyDType, check_numeric};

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
    scalars(py)?
        .1
        .bind(py)
        .get_item(dtype.name())?
        .ok_or_else(|| crate::error::unsupported(dtype.name()))
}

/// `s` as the Python object `item()` and `tolist()` give: `bool`, `int`, `float` or `complex`.
pub fn builtin(py: Python<'_>, s: Scalar) -> PyResult<Bound<'_, PyAny>> {
    Ok(match s {
        Scalar::Bool(v) => PyBool::new(py, v).to_owned().into_any(),
        Scalar::U64(v) => v.into_pyobject(py)?.into_any(),
        Scalar::F32(v) => PyFloat::new(py, v.into()).into_any(),
        Scalar::F16(v) => PyFloat::new(py, v.to_f64()).into_any(),
        Scalar::F64(v) => PyFloat::new(py, v).into_any(),
        Scalar::C64(_) | Scalar::C128(_) => {
            let c = s.to_c128();
            PyComplex::from_doubles(py, c.re, c.im).into_any()
        }
        s => match s.to_i64() {
            Some(v) if s.dtype().is_integer() => v.into_pyobject(py)?.into_any(),
            _ => return Err(crate::error::unsupported(s.dtype().name())),
        },
    })
}

/// `s` as a numers scalar (`numers.int8(3)`): what indexing and full reductions give.
pub fn to_py(py: Python<'_>, s: Scalar) -> PyResult<Py<PyAny>> {
    Ok(class_of(py, s.dtype())?.call1((builtin(py, s)?,))?.unbind())
}

pub fn is_scalar(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    obj.is_instance(scalars(obj.py())?.0.bind(obj.py()))
}

/// The value of a numers scalar.
pub fn scalar_of(obj: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    let dtype = obj.getattr("dtype")?.cast_into::<PyDType>()?.get().0;
    coerce(&obj.getattr("_v")?, dtype)
}

fn big_int(v: &Bound<'_, PyAny>) -> PyErr {
    PyOverflowError::new_err(format!("Python integer {v} is too large for numers"))
}

/// A Python `int` (or anything with `__index__`) as a core scalar: `int64`, else `uint64`.
fn int_scalar(obj: &Bound<'_, PyAny>) -> PyResult<(i128, Scalar)> {
    let v: i128 = obj.extract().map_err(|_| big_int(obj))?;
    let s = match (i64::try_from(v), u64::try_from(v)) {
        (Ok(i), _) => Scalar::I64(i),
        (_, Ok(u)) => Scalar::U64(u),
        _ => return Err(big_int(obj)),
    };
    Ok((v, s))
}

/// The scalar a Python number or numers scalar stands for, with NumPy's default dtype (`int` is
/// `int64`, or `uint64` above it); `None` for anything else.
pub fn infer(obj: &Bound<'_, PyAny>) -> PyResult<Option<Scalar>> {
    Ok(Some(if is_scalar(obj)? {
        scalar_of(obj)?
    } else if let Ok(b) = obj.cast::<PyBool>() {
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
    let dtype = check_numeric(dtype)?;
    let s = if obj.is_instance_of::<PyInt>() && !obj.is_instance_of::<PyBool>() && !is_scalar(obj)?
    {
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
    } else if let Ok(text) = obj.cast::<PyString>() {
        let kind = match dtype.kind_char() {
            'b' => "bool",
            'i' | 'u' => "int",
            'c' => "complex",
            _ => "float",
        };
        let parsed = obj.py().import("builtins")?.getattr(kind)?.call1((text,))?;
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
    match s {
        Scalar::F16(_) | Scalar::F32(_) | Scalar::F64(_)
            if dtype.is_integer() && !s.is_finite() =>
        {
            Err(if s.is_nan() {
                PyValueError::new_err("cannot convert float NaN to integer")
            } else {
                PyOverflowError::new_err("cannot convert float infinity to integer")
            })
        }
        Scalar::C64(_) | Scalar::C128(_) if !dtype.is_complex() => Err(PyTypeError::new_err(
            format!("cannot convert complex to {}", dtype.name()),
        )),
        _ => s
            .cast_unsafe(dtype)
            .map_err(|e| crate::error::to_py(obj.py(), e, "setitem")),
    }
}

/// An operand of a ufunc, as NEP 50 sees it.
pub enum Operand {
    Array(Array),
    /// numers scalars and Python `bool`: strong, they keep their dtype.
    Scalar(Scalar),
    /// Python `int`, `float`, `complex`: weak, they take the dtype of the other operands.
    Int(i128),
    Float(f64),
    Complex(Complex<f64>),
}

impl Operand {
    /// `obj` as an operand; `None` if numers cannot take it (the operator returns
    /// `NotImplemented`). Only exact Python numbers are weak: `numpy.float64` keeps its dtype.
    pub fn of(obj: &Bound<'_, PyAny>) -> PyResult<Option<Operand>> {
        if let Ok(a) = obj.cast::<crate::array::PyArray>() {
            return Ok(Some(Operand::Array(a.borrow().inner.clone())));
        }
        if is_scalar(obj)? || obj.is_instance_of::<PyBool>() {
            return Ok(Some(Operand::Scalar(scalar_of_any(obj)?)));
        }
        if obj.is_instance_of::<PyInt>() {
            return Ok(Some(Operand::Int(int_scalar(obj)?.0)));
        }
        if obj.is_exact_instance_of::<PyFloat>() {
            return Ok(Some(Operand::Float(obj.extract()?)));
        }
        if let Ok(c) = obj.cast_exact::<PyComplex>() {
            return Ok(Some(Operand::Complex(Complex::new(c.real(), c.imag()))));
        }
        match to_array(obj, None) {
            Ok((a, _)) => Ok(Some(Operand::Array(a))),
            Err(e) if e.is_instance_of::<PyTypeError>(obj.py()) => Ok(None),
            Err(e) => Err(e),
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
            Operand::Float(v) => Input::Float(v),
            Operand::Complex(v) => Input::Complex(v),
        }
    }

    /// Python numbers as the dtypes `numers.asarray` gives them, when no operand is typed
    /// (`numers.add(1, 2)` is `int64`, as in NumPy).
    pub fn strong(self) -> Operand {
        match self {
            Operand::Int(v) => Operand::Scalar(match i64::try_from(v) {
                Ok(i) => Scalar::I64(i),
                Err(_) => Scalar::U64(v as u64),
            }),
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
            Operand::Int(v) => match i64::try_from(v) {
                Ok(i) => Scalar::I64(i),
                Err(_) => Scalar::U64(v as u64),
            },
            Operand::Float(v) => Scalar::F64(v),
            Operand::Complex(v) => Scalar::C128(v),
        };
        Array::from_scalar(s).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

fn scalar_of_any(obj: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    infer(obj)?.ok_or_else(|| PyTypeError::new_err("not a scalar"))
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
    let a =
        Array::from_scalar(scalar_of(obj)?).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(numers::array_str(&a, &numers::get_printoptions()))
}
