//! `numpy.testing` assertions and small utilities: `base_repr`, `format_float_*`, dtype queries
//! (`result_type`, `can_cast`, `promote_types`, `isdtype`).
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyComplex, PyDict, PyFloat, PyInt, PyString, PyType};

use numers::misc::{self, FloatPos, FloatSci, Kind, Trim};
use numers::{Array, Casting, DType, testing};

use crate::array::PyArray;
use crate::convert::{sized, to_array, to_array_kept};
use crate::dtype::{PyDType, shaped_dtype, to_dtype};
use crate::error::guard;
use crate::scalar::{infer, to_py};

type Obj<'py> = Bound<'py, PyAny>;

fn arr(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(o, None)?.0)
}

/// `o` as an array, in the byte order it has.
fn kept(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array_kept(o, None)?.0)
}

/// Runs a `numpy.testing` assertion; NumPy's message if it fails, `None` if it holds.
#[pyfunction]
#[pyo3(signature = (kind, actual, desired, rtol=1e-7, atol=0.0, equal_nan=true, strict=false, decimal=6, dtype=None))]
#[allow(clippy::too_many_arguments)]
pub fn _assert(
    kind: &str,
    actual: &Obj<'_>,
    desired: &Obj<'_>,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
    strict: bool,
    decimal: i32,
    dtype: Option<&Obj<'_>>,
) -> PyResult<Option<String>> {
    let r = if kind == "approx_equal" {
        testing::assert_approx_equal(actual.extract()?, desired.extract()?, decimal)
    } else {
        // The comparisons take the arrays as they are: a strict one checks the byte order.
        let read = if matches!(kind, "nulp" | "max_ulp") {
            arr
        } else {
            kept
        };
        let (x, y) = (read(actual)?, read(desired)?);
        match kind {
            "array_equal" => testing::assert_array_equal(&x, &y, strict),
            "allclose" => testing::assert_allclose(&x, &y, rtol, atol, equal_nan, strict),
            "almost_equal" => testing::assert_almost_equal(&x, &y, decimal),
            "array_less" => testing::assert_array_less(&x, &y, strict),
            "nulp" => testing::assert_array_almost_equal_nulp(&x, &y, rtol),
            _ => {
                let d = dtype.filter(|d| !d.is_none()).map(to_dtype).transpose()?;
                testing::assert_array_max_ulp(&x, &y, rtol, d)
            }
        }
    };
    let Err(d) = r else { return Ok(None) };
    let why = d.reason.to_string();
    if why.starts_with("Cannot compare structured") {
        return Err(PyTypeError::new_err(why)); // as NumPy: they do not compare at all
    }
    Ok(Some(d.to_string()))
}

/// The places of `assert_array_compare` that pass any comparison (matching NaNs and infinities), or
/// the text of why the operands fail before it.
#[pyfunction]
pub fn _same_locations(
    x: &Obj<'_>,
    y: &Obj<'_>,
    equal_nan: bool,
    equal_inf: bool,
    strict: bool,
) -> PyResult<Py<PyAny>> {
    let py = x.py();
    let (a, b) = (kept(x)?, kept(y)?);
    Ok(
        match testing::same_locations(&a, &b, equal_nan, equal_inf, strict) {
            Ok(places) => Py::new(py, PyArray::new(places))?.into_any(),
            Err(why) => why.to_string().into_pyobject(py)?.into_any().unbind(),
        },
    )
}

/// The text of a number in the given base.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.base_repr.html
#[pyfunction]
#[pyo3(signature = (number, base=2, padding=0))]
pub fn base_repr(py: Python<'_>, number: i64, base: u32, padding: usize) -> PyResult<String> {
    misc::base_repr(number, base, padding).map_err(|e| match e {
        numers::Error::InvalidValue => {
            PyValueError::new_err("Bases greater than 36 not handled in base_repr.")
        }
        e => crate::error::to_py(py, e, "base_repr"),
    })
}

/// The binary text of an integer, in two's complement with a width.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.binary_repr.html
#[pyfunction]
#[pyo3(signature = (num, width=None))]
pub fn binary_repr(py: Python<'_>, num: i64, width: Option<usize>) -> PyResult<String> {
    misc::binary_repr(num, width).map_err(|e| match e {
        numers::Error::InvalidValue => PyValueError::new_err("Insufficient bit width provided"),
        e => crate::error::to_py(py, e, "binary_repr"),
    })
}

fn trim(t: &str) -> PyResult<Trim> {
    Ok(match t {
        "k" => Trim::Keep,
        "." => Trim::Dot,
        "0" => Trim::Zero,
        "-" => Trim::Minus,
        _ => {
            return Err(PyValueError::new_err(
                "trim must be one of 'k', '.', '0' or '-'",
            ));
        }
    })
}

/// Refuses the numbers of digits that NumPy, which reads them as C ints, does.
fn fits(digits: [Option<usize>; 4]) -> PyResult<()> {
    match digits.into_iter().flatten().max() {
        Some(n) if i32::try_from(n).is_err() => Err(PyOverflowError::new_err(
            "Python int too large to convert to C int",
        )),
        _ => Ok(()),
    }
}

/// The number that `format_float_*` writes: a real one, or a 0-d array of it.
fn real_number(x: &Obj<'_>) -> PyResult<numers::Scalar> {
    let element = match x.cast::<PyArray>() {
        Ok(a) => {
            let a = a.borrow();
            if a.inner.ndim() > 0 {
                return Err(PyTypeError::new_err(
                    "only 0-dimensional arrays can be converted to Python scalars",
                ));
            }
            a.inner.get_scalar(&[]).ok()
        }
        Err(_) => infer(x)?,
    };
    let s = element.ok_or_else(|| {
        let kind = x.get_type();
        PyTypeError::new_err(format!("must be real number, not {kind}"))
    })?;
    Ok(match s.dtype() {
        d if d.is_integer() || d == DType::Bool => numers::Scalar::F64(s.to_f64().unwrap_or(0.0)),
        _ => s,
    })
}

/// The value of a float128 scalar.
fn quad(x: &Obj<'_>) -> PyResult<Option<numers::f128>> {
    let a = crate::scalar::float128_array(x)?;
    Ok(a.and_then(|a| a.to_vec()?.first().copied()))
}

/// The text of a float in positional notation.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.format_float_positional.html
#[pyfunction]
#[pyo3(signature = (x, precision=None, unique=true, fractional=true, trim="k", sign=false, pad_left=None, pad_right=None, min_digits=None))]
#[allow(clippy::too_many_arguments)]
pub fn format_float_positional(
    py: Python<'_>,
    x: &Obj<'_>,
    precision: Option<usize>,
    unique: bool,
    fractional: bool,
    trim: &str,
    sign: bool,
    pad_left: Option<usize>,
    pad_right: Option<usize>,
    min_digits: Option<usize>,
) -> PyResult<String> {
    fits([precision, pad_left, pad_right, min_digits])?;
    let o = FloatPos {
        precision,
        unique,
        fractional,
        trim: self::trim(trim)?,
        sign,
        pad_left,
        pad_right,
        min_digits,
    };
    if let Some(x) = quad(x)? {
        return guard(py, "format_float", || {
            misc::format_float128(x, false, &o, 0)
        });
    }
    let s = real_number(x)?;
    crate::error::guard(py, "format_float_positional", || {
        misc::format_float_positional(s, &o)
    })
}

/// The text of a float in scientific notation.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.format_float_scientific.html
#[pyfunction]
#[pyo3(signature = (x, precision=None, unique=true, trim="k", sign=false, pad_left=None, exp_digits=None, min_digits=None))]
#[allow(clippy::too_many_arguments)]
pub fn format_float_scientific(
    py: Python<'_>,
    x: &Obj<'_>,
    precision: Option<usize>,
    unique: bool,
    trim: &str,
    sign: bool,
    pad_left: Option<usize>,
    exp_digits: Option<usize>,
    min_digits: Option<usize>,
) -> PyResult<String> {
    fits([precision, pad_left, exp_digits, min_digits])?;
    if let Some(x) = quad(x)? {
        let o = FloatPos {
            precision,
            unique,
            trim: self::trim(trim)?,
            sign,
            pad_left,
            min_digits,
            ..Default::default()
        };
        let exp = exp_digits.unwrap_or(0);
        return guard(py, "format_float", || {
            misc::format_float128(x, true, &o, exp)
        });
    }
    let s = real_number(x)?;
    let o = FloatSci {
        precision,
        unique,
        trim: self::trim(trim)?,
        sign,
        pad_left,
        exp_digits,
        min_digits,
    };
    crate::error::guard(py, "format_float_scientific", || {
        misc::format_float_scientific(s, &o)
    })
}

#[pyfunction]
pub fn isfortran(a: &Bound<'_, PyArray>) -> bool {
    misc::isfortran(&a.borrow().inner)
}

/// A dtype argument: a dtype, an array or a scalar (its dtype).
fn dtype_arg(o: &Obj<'_>) -> PyResult<DType> {
    if let Ok(a) = o.cast::<PyArray>() {
        return Ok(a.borrow().inner.dtype());
    }
    if crate::scalar::is_scalar(o)? {
        return to_dtype(&o.getattr("dtype")?);
    }
    // Arrays of other libraries: what counts is their dtype.
    if !o.is_instance_of::<PyType>() && o.hasattr("__array_interface__")? {
        return to_dtype(&o.getattr("dtype")?);
    }
    to_dtype(o)
}

/// `isdtype(dtype, kinds)` / `issubdtype`, kinds named as NumPy's (`'integral'`, ...) or dtypes.
#[pyfunction]
pub fn _isdtype(
    dtype: &Obj<'_>,
    #[pyo3(from_py_with = sized)] kinds: Vec<Bound<'_, PyAny>>,
) -> PyResult<bool> {
    let is_dtype = |o: &Obj<'_>| o.is_instance_of::<PyDType>() || o.is_instance_of::<PyType>();
    if !is_dtype(dtype) {
        return Err(PyTypeError::new_err(format!(
            "dtype argument must be a NumPy dtype, but it is a {}.",
            dtype.get_type().str()?
        )));
    }
    let d = dtype_arg(dtype)?;
    let mut ks = Vec::with_capacity(kinds.len());
    for k in &kinds {
        if !is_dtype(k) && !k.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(format!(
                "kind argument must be comprised of NumPy dtypes or strings only, but is a {}.",
                k.get_type().str()?
            )));
        }
        ks.push(match k.extract::<String>().as_deref() {
            Ok("bool") => Kind::Bool,
            Ok("signed integer") => Kind::SignedInteger,
            Ok("unsigned integer") => Kind::UnsignedInteger,
            Ok("integral") => Kind::Integral,
            Ok("real floating") => Kind::RealFloating,
            Ok("complex floating") => Kind::ComplexFloating,
            Ok("numeric") => Kind::Numeric,
            Ok(_) => {
                return Err(PyValueError::new_err(format!(
                    "kind argument is a string, but {} is not a known kind name.",
                    k.repr()?
                )));
            }
            _ => Kind::Exact(to_dtype(k)?),
        });
    }
    Ok(misc::isdtype(d, &ks))
}

/// One dtype object promoted with itself is returned as it is, with its metadata.
#[pyfunction]
pub fn promote_types<'py>(type1: &Obj<'py>, type2: &Obj<'py>) -> PyResult<Bound<'py, PyDType>> {
    if type1.is(type2)
        && let Ok(d) = type1.cast::<PyDType>()
    {
        // Records come out packed, so only a packed one stays itself.
        let packed = |a: DType| numers::promote_types(a, a).is_ok_and(|p| p == a);
        if d.get().0.is_native() && (d.get().0.fields().is_none() || packed(d.get().0)) {
            return Ok(d.clone());
        }
        // NumPy keeps the metadata of byte-swapped strings only.
        if d.get().0.kind_char() == 'U' {
            return Bound::new(type1.py(), d.get().native());
        }
    }
    let ((a, shape), (b, other)) = (shaped_dtype(type1, false)?, shaped_dtype(type2, false)?);
    let out = numers::promote_types(a, b)
        .map_err(|e| crate::error::to_py(type1.py(), e, "promote_types"))?;
    // Two subarray dtypes of one shape promote their bases.
    if shape != other {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "invalid type promotion between subarray dtypes of different shapes",
        ));
    }
    if !shape.is_empty() {
        return Bound::new(type1.py(), PyDType::shaped(out, shape));
    }
    // NumPy returns an argument that already is the result, in native byte order; only flexible
    // dtypes keep metadata.
    for t in [type1, type2] {
        if let Ok(d) = t.cast::<PyDType>() {
            if d.get().is_promotion(out) {
                return Ok(d.clone());
            }
            if out.is_text() && !d.get().0.is_native() {
                let native = d.get().native();
                if native.is_promotion(out) {
                    return Bound::new(type1.py(), native);
                }
            }
        }
    }
    Bound::new(type1.py(), PyDType::from(out))
}

/// The smallest dtype that holds the value of a number or 0-d array; the dtype of other arrays.
#[pyfunction]
#[pyo3(signature = (a, /))]
pub fn min_scalar_type(a: &Obj<'_>) -> PyResult<PyDType> {
    let py = a.py();
    let x = to_array(a, None)?.0;
    if x.ndim() > 0 || !x.dtype().is_numeric() {
        return Ok(x.dtype().into());
    }
    let s = guard(py, "min_scalar_type", || x.get_scalar(&[]))?;
    Ok(numers::dtype::min_scalar_type_of(s).into())
}

#[pyfunction]
pub fn _common_type(#[pyo3(from_py_with = sized)] dtypes: Vec<Obj<'_>>) -> PyResult<PyDType> {
    let dtypes = dtypes.iter().map(to_dtype).collect::<PyResult<Vec<_>>>()?;
    let d = numers::common_type(&dtypes)
        .map_err(|_| PyTypeError::new_err("can't get common type for non-numeric array"))?;
    Ok(d.into())
}

/// Whether two arrays have an element in common.
#[pyfunction]
#[pyo3(signature = (a, b, /, max_work=Some(-1)))]
pub fn shares_memory(a: &Obj<'_>, b: &Obj<'_>, max_work: Option<isize>) -> PyResult<bool> {
    let (x, y) = (to_array_kept(a, None)?.0, to_array_kept(b, None)?.0);
    let _ = max_work; // the exact answer never takes long enough to give up
    Ok(a.py().detach(|| x.shares_memory(&y)))
}

/// Whether two arrays might have an element in common: whether the memory they span overlaps.
#[pyfunction]
#[pyo3(signature = (a, b, /, max_work=None))]
pub fn may_share_memory(a: &Obj<'_>, b: &Obj<'_>, max_work: Option<isize>) -> PyResult<bool> {
    if max_work.is_some_and(|w| w != 0) {
        return shares_memory(a, b, max_work);
    }
    Ok(to_array_kept(a, None)?
        .0
        .may_share_memory(&to_array_kept(b, None)?.0))
}

/// An array on the memory of any object with `__dlpack__`.
#[pyfunction]
#[pyo3(signature = (x, /, *, device=None, copy=None))]
pub fn from_dlpack<'py>(
    x: &Obj<'py>,
    device: Option<&Obj<'py>>,
    copy: Option<bool>,
) -> PyResult<PyArray> {
    let py = x.py();
    if let Some(d) = device.filter(|d| !d.is_none())
        && !d.eq("cpu")?
    {
        return Err(PyValueError::new_err(format!(
            "Device not understood. Only \"cpu\" is allowed, but received: {d}"
        )));
    }
    let export = x.getattr("__dlpack__")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dl_device", device.filter(|d| !d.is_none()).map(|_| (1, 0)))?;
    kwargs.set_item("copy", copy)?;
    kwargs.set_item("max_version", (1, 0))?;
    let capsule = match export.call((), Some(&kwargs)) {
        // A producer from before DLPack 1.0 takes no arguments.
        Err(e) if e.is_instance_of::<PyTypeError>(py) && device.is_none() && copy.is_none() => {
            export.call0()?
        }
        r => r?,
    };
    Ok(PyArray {
        inner: crate::ffi::from_dlpack_capsule(&capsule)?,
        base: Some(capsule.unbind()),
    })
}

/// The attributes of `numers.finfo` (and its `str`), `None` if `dtype` is no float or complex.
#[pyfunction]
pub fn _finfo<'py>(dtype: &Obj<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let py = dtype.py();
    let Ok(i) = to_dtype(dtype)?.finfo() else {
        return Ok(None);
    };
    let out = PyDict::new(py);
    out.set_item("dtype", PyDType::from(i.dtype))?;
    out.set_item("_str", i.to_string())?;
    for (name, v) in [
        ("eps", i.eps),
        ("epsneg", i.epsneg),
        ("max", i.max),
        ("min", i.min),
        ("tiny", i.smallest_normal),
        ("smallest_normal", i.smallest_normal),
        ("smallest_subnormal", i.smallest_subnormal),
        ("resolution", i.resolution),
    ] {
        out.set_item(name, to_py(py, v)?)?;
    }
    for (name, v) in [
        ("bits", i.bits),
        ("precision", i.precision),
        ("nmant", i.nmant),
        ("machep", i.machep),
        ("negep", i.negep),
        ("minexp", i.minexp),
        ("maxexp", i.maxexp),
        ("nexp", i.nexp),
        ("iexp", i.iexp),
    ] {
        out.set_item(name, v)?;
    }
    Ok(Some(out))
}

/// `(bits, min, max, str)` of `numers.iinfo`, `None` if `dtype` is no integer.
#[pyfunction]
pub fn _iinfo(dtype: &Obj<'_>) -> PyResult<Option<(i32, i128, i128, String)>> {
    let info = to_dtype(dtype)?.iinfo().ok();
    Ok(info.map(|i| (i.bits, i.min, i.max, i.to_string())))
}

/// Whether a cast between dtypes can happen under the casting rule.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.can_cast.html
#[pyfunction]
#[pyo3(signature = (from_, to, casting="safe"))]
pub fn can_cast(from_: &Obj<'_>, to: &Obj<'_>, casting: &str) -> PyResult<bool> {
    if from_.is_exact_instance_of::<PyInt>()
        || from_.is_exact_instance_of::<PyFloat>()
        || from_.is_exact_instance_of::<PyComplex>()
    {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "can_cast() does not support Python ints, floats, and complex because the result used to depend on the value.",
        ));
    }
    if from_.is_none() || to.is_none() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "did not understand one of the types; 'None' not accepted",
        ));
    }
    let rule = Casting::parse(casting).map_err(|_| {
        PyValueError::new_err(format!(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe' (got '{casting}')"
        ))
    })?;
    Ok(numers::can_cast(dtype_arg(from_)?, to_dtype(to)?, rule))
}

/// The weak operand of a Python number, `None` for anything else.
fn weak(a: &Obj<'_>) -> PyResult<Option<numers::dtype::Operand>> {
    use numers::dtype::Operand;
    Ok(Some(if a.is_exact_instance_of::<PyBool>() {
        Operand::Bool
    } else if a.is_exact_instance_of::<PyInt>() {
        Operand::Int(a.extract()?)
    } else if a.is_exact_instance_of::<PyFloat>() {
        Operand::Float(a.extract()?)
    } else if a.is_exact_instance_of::<PyComplex>() {
        Operand::Complex
    } else {
        return Ok(None);
    }))
}

/// What `a`, converted to an array of `dtype`, counts as in dtype promotion. A number never widens
/// the dtype for its value.
pub fn weak_operand(a: &Obj<'_>, dtype: DType) -> PyResult<numers::dtype::Operand> {
    use numers::dtype::Operand;
    Ok(match weak(a)? {
        Some(Operand::Int(_)) => Operand::Int(0),
        Some(w) => w,
        None => Operand::Array(dtype),
    })
}

/// `result_type(*arrays_and_dtypes)`, with Python numbers weak (NEP 50). A lone dtype is returned
/// as it is, with its metadata.
#[pyfunction]
#[pyo3(signature = (*args))]
pub fn result_type<'py>(py: Python<'py>, args: Vec<Obj<'py>>) -> PyResult<Bound<'py, PyDType>> {
    use numers::dtype::Operand;
    if let [only] = &args[..]
        && let Ok(d) = only.cast::<PyDType>()
        && d.get().0.is_native()
        && d.get().0.fields().is_none()
    {
        return Ok(d.clone());
    }
    let mut ops = Vec::with_capacity(args.len());
    for a in &args {
        ops.push(match weak(a)? {
            Some(w) => w,
            None => Operand::Array(dtype_arg(a)?),
        });
    }
    // Next to anything but a time, a Python int counts for its kind only (NEP 50): its value
    // is not looked at.
    if ops.len() > 1
        && !ops
            .iter()
            .any(|o| matches!(o, Operand::Array(d) if d.is_time()))
    {
        for o in &mut ops {
            if matches!(o, Operand::Int(_)) {
                *o = Operand::Int(0);
            }
        }
    }
    let out =
        numers::dtype::result_type(&ops).map_err(|e| crate::error::to_py(py, e, "result_type"))?;
    Bound::new(py, PyDType::from(out))
}
