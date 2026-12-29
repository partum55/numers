//! Elementwise and numerical helpers: `isclose`, `nan_to_num`, `diff`, `gradient`, `convolve`,
//! `interp`, `cov`, `digitize`, histograms, complex helpers.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyRuntimeError, PyRuntimeWarning, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyString, PyTuple, PyType};

use numers::math_fn::{self, Bins, ConvolveMode, Spacing};
use numers::{Array, DType};

use crate::array::{PyArray, result};
use crate::convert::{sized, to_array, to_array_kept};
use crate::error::{capture, deprecated, guard, signal};
use crate::ffi::shared_mut;
use crate::methods::{dtype_opt, write_out};
use crate::scalar::infer;

type Obj<'py> = Bound<'py, PyAny>;

fn arr(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(o, None)?.0)
}

/// `o` as an array in the byte order it has, for what keeps it.
fn kept(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array_kept(o, None)?.0)
}

fn opt(o: Option<&Obj<'_>>) -> PyResult<Option<Array>> {
    o.filter(|o| !o.is_none()).map(arr).transpose()
}

fn floats(o: &Obj<'_>) -> PyResult<Vec<f64>> {
    let a = arr(o)?;
    // Times are no numbers here: NumPy reads these safely.
    let casting = match a.dtype().is_time() {
        true => numers::Casting::Safe,
        false => numers::Casting::Unsafe,
    };
    let f = guard(o.py(), "astype", || {
        numers::manip::astype_with(&a, DType::F64, numers::CopyOrder::C, casting, true)?
            .try_copy(numers::Order::C)
    })?;
    Ok(f.to_vec::<f64>().unwrap_or_default())
}

fn tuple(py: Python<'_>, parts: Vec<Py<PyAny>>) -> PyResult<Py<PyAny>> {
    Ok(PyTuple::new(py, parts)?.into_any().unbind())
}

fn new(py: Python<'_>, a: Array) -> PyResult<Py<PyAny>> {
    result(py, a, None)
}

/// `isclose`, `allclose`, `array_equal`, `array_equiv`.
#[pyfunction]
#[pyo3(signature = (kind, a, b, rtol, atol, equal_nan=false))]
pub fn _compare(
    py: Python<'_>,
    kind: &str,
    a: &Obj<'_>,
    b: &Obj<'_>,
    rtol: &Obj<'_>,
    atol: &Obj<'_>,
    equal_nan: bool,
) -> PyResult<Py<PyAny>> {
    // A Python number takes the dtype of a float array on the other side (NEP 50).
    let weak = |o: &Obj<'_>, other: &Obj<'_>| -> PyResult<Array> {
        let typed = other
            .cast::<PyArray>()
            .map(|a| a.borrow().inner.dtype())
            .ok()
            .filter(|d| d.is_float());
        match o.is_exact_instance_of::<PyFloat>() || o.is_exact_instance_of::<PyInt>() {
            true => Ok(to_array(o, typed)?.0),
            false => arr(o),
        }
    };
    let (x, y) = (weak(a, b)?, weak(b, a)?);
    let flag = |r: numers::Result<bool>| -> PyResult<Py<PyAny>> {
        let v = guard(py, kind, || r)?;
        Ok(pyo3::types::PyBool::new(py, v)
            .to_owned()
            .into_any()
            .unbind())
    };
    if !kind.ends_with("close") {
        return match kind {
            "array_equal" => flag(math_fn::array_equal(&x, &y, equal_nan)),
            _ => flag(math_fn::array_equiv(&x, &y)),
        };
    }
    let plain = |t: &Obj<'_>| -> Option<f64> {
        let t = t.cast_exact::<PyFloat>().ok()?.value();
        t.is_finite().then_some(t)
    };
    // The tolerances of times are times, and NumPy refuses others.
    let times = x.dtype().is_time() || y.dtype().is_time();
    if let (Some(rt), Some(at)) = (plain(rtol), plain(atol))
        && !times
    {
        return match kind {
            "isclose" => new(
                py,
                guard(py, kind, || math_fn::isclose(&x, &y, rt, at, equal_nan))?,
            ),
            _ => flag(math_fn::allclose(&x, &y, rt, at, equal_nan)),
        };
    }
    let (rt, at) = (arr(rtol)?, arr(atol)?);
    // A typed tolerance widens the elements, Python's numbers do not.
    let mut x = x;
    for (given, t) in [(rtol, &rt), (atol, &at)] {
        if given.cast_exact::<PyFloat>().is_err()
            && given.cast_exact::<PyInt>().is_err()
            && t.dtype().is_float()
            && x.dtype().is_numeric()
        {
            let to = numers::promote_types(x.dtype(), t.dtype())
                .map_err(|e| crate::error::to_py(py, e, kind))?;
            x = guard(py, kind, || x.astype(to))?;
        }
    }
    if !(numers::manip::all_finite(&rt) && numers::manip::all_finite(&at)) {
        let msg = format!("One of rtol or atol is not valid, atol: {atol}, rtol: {rtol}");
        let msg = std::ffi::CString::new(msg)?;
        PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &msg, 1)?;
    }
    let close = guard(py, kind, || match (rt.ndim(), at.ndim()) {
        (0, 0) if !times && !rt.dtype().is_time() && !at.dtype().is_time() => {
            let number = |t: &Array| {
                t.astype(DType::F64)?
                    .get_scalar(&[])?
                    .to_f64()
                    .ok_or(numers::Error::InvalidValue)
            };
            math_fn::isclose(&x, &y, number(&rt)?, number(&at)?, equal_nan)
        }
        _ => math_fn::isclose_with(&x, &y, &rt, &at, equal_nan),
    })?;
    if kind == "isclose" {
        return new(py, close);
    }
    let mut all = true;
    flag(
        close
            .for_each_scalar(|_, s| all &= s.to_bool())
            .map(|()| all),
    )
}

/// One-array elementwise helpers: `isposinf`, `isneginf`, `sinc`, `i0`, `fix`, `iscomplex`,
/// `isreal`, `sort_complex`, `angle` (`deg`).
#[pyfunction]
#[pyo3(signature = (kind, x, deg=false, out=None))]
pub fn _unary(
    py: Python<'_>,
    kind: &str,
    x: &Obj<'_>,
    deg: bool,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let a = arr(x)?;
    if kind == "fix" {
        deprecated(
            py,
            "numpy.fix is deprecated. Use numpy.trunc instead, which is faster and follows the \
             Array API standard.",
        )?;
    }
    let r = guard(py, kind, || match kind {
        "isposinf" => math_fn::isposinf(&a),
        "isneginf" => math_fn::isneginf(&a),
        "sinc" => math_fn::sinc(&a),
        "i0" => math_fn::i0(&a),
        "fix" => numers::misc::fix(&a, None),
        "iscomplex" => numers::complex::iscomplex(&a),
        "isreal" => numers::complex::isreal(&a),
        "sort_complex" => numers::complex::sort_complex(&a),
        _ => numers::complex::angle(&a, deg),
    })?;
    if let Some(out) = out {
        write_out(py, &r, &out, kind, "")?;
        return Ok(out.into_any().unbind());
    }
    new(py, r)
}

/// Whether the `dtype.type` of `x` is complex, as NumPy reads an object that has a dtype of its own;
/// else whether the array made of `x` is.
fn complex_obj(x: &Obj<'_>) -> PyResult<bool> {
    if !x.is_instance_of::<PyArray>()
        && let Ok(scalar) = x.getattr("dtype").and_then(|d| d.getattr("type"))
    {
        let complex = x.py().import("numers")?.getattr("complexfloating")?;
        return scalar.cast::<PyType>()?.is_subclass(&complex);
    }
    Ok(numers::complex::iscomplexobj(&arr(x)?))
}

/// Whether the input has a complex dtype.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.iscomplexobj.html
#[pyfunction]
pub fn iscomplexobj(x: &Obj<'_>) -> PyResult<bool> {
    complex_obj(x)
}

/// Whether the input does not have a complex dtype.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.isrealobj.html
#[pyfunction]
pub fn isrealobj(x: &Obj<'_>) -> PyResult<bool> {
    Ok(!complex_obj(x)?)
}

/// The real part if all imaginary parts are close to zero, else the input.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.real_if_close.html
#[pyfunction]
#[pyo3(signature = (a, tol=100.0))]
pub fn real_if_close(py: Python<'_>, a: &Obj<'_>, tol: f64) -> PyResult<Py<PyAny>> {
    let x = kept(a)?;
    let r = guard(py, "real_if_close", || math_or_self(&x, tol))?;
    new(py, r)
}

fn math_or_self(x: &Array, tol: f64) -> numers::Result<Array> {
    Ok(numers::complex::real_if_close(x, tol)?.unwrap_or_else(|| x.clone()))
}

/// The input with NaN, inf and -inf replaced by numbers.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.nan_to_num.html
#[pyfunction]
#[pyo3(signature = (x, copy=true, nan=0.0, posinf=None, neginf=None))]
pub fn nan_to_num(
    py: Python<'_>,
    x: &Obj<'_>,
    copy: bool,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let a = kept(x)?;
    if !copy {
        guard(py, "nan_to_num", || {
            math_fn::nan_to_num_in_place(shared_mut(&a), nan, posinf, neginf)
        })?;
        return Ok(x.clone().unbind());
    }
    new(
        py,
        guard(py, "nan_to_num", || {
            math_fn::nan_to_num(&a, nan, posinf, neginf)
        })?,
    )
}

/// The input with jumps larger than the period unwrapped.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.unwrap.html
#[pyfunction]
#[pyo3(signature = (p, discont=None, axis=-1, *, period=None))]
pub fn unwrap(
    py: Python<'_>,
    p: &Obj<'_>,
    discont: Option<f64>,
    axis: isize,
    period: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let mut a = arr(p)?;
    let by = match period {
        Some(p) => p.clone(),
        None => PyFloat::new(py, std::f64::consts::TAU).into_any(),
    };
    let own = Bound::new(py, PyArray::new(a.clone()))?.into_any();
    let to = crate::misc::result_type(py, vec![own, by])?.get().0;
    if !(to.is_float() || to == DType::F128 || to.is_integer() && !to.is_unsigned()) {
        let dtypes = py.import("numers.dtypes")?;
        let class = |d: numers::DType| -> PyResult<String> {
            let of = dtypes.call_method1("_class_of", (crate::dtype::PyDType::from(d),))?;
            Ok(of.repr()?.to_string())
        };
        let (own, disc) = (class(to)?, class(numers::DType::F64)?);
        return Err(PyTypeError::new_err(format!(
            "ufunc '_unwrap' did not contain a loop with signature matching types ({own}, {disc}, {own}) -> {own}"
        )));
    }
    if to != a.dtype() {
        a = guard(py, "_unwrap", || a.astype(to))?;
    }
    // In the class of `p`; a masked array keeps its mask.
    let like = |r: Py<PyAny>| match p.getattr_opt("_numers_wrap")? {
        Some(wrap) => Ok(wrap.call1((r,))?.unbind()),
        None => crate::ufunc::wrap_result(&[p], r),
    };
    if let Some(period) = period
        && to.is_integer()
    {
        let period = period.extract::<i64>()?;
        let r = guard(py, "_unwrap", || {
            math_fn::unwrap_int(&a, discont, axis, period)
        })?;
        return like(new(py, r)?);
    }
    let period = period.map_or(Ok(std::f64::consts::TAU), |p| p.extract())?;
    let r = guard(py, "_unwrap", || math_fn::unwrap(&a, discont, axis, period))?;
    like(new(py, r)?)
}

/// The n-th discrete difference along an axis.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.diff.html
#[pyfunction]
#[pyo3(signature = (a, n=1, axis=-1, prepend=None, append=None))]
pub fn diff(
    py: Python<'_>,
    a: &Obj<'_>,
    n: i64,
    axis: isize,
    prepend: Option<&Obj<'_>>,
    append: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    if n == 0 {
        return Ok(a.clone().unbind()); // NumPy gives the argument itself back
    }
    let n = usize::try_from(n)
        .map_err(|_| PyValueError::new_err(format!("order must be non-negative but got {n}")))?;
    let (x, pre, app) = (arr(a)?, opt(prepend)?, opt(append)?);
    new(
        py,
        guard(py, "subtract", || {
            math_fn::diff(&x, n, axis, pre.as_ref(), app.as_ref())
        })?,
    )
}

/// The differences between consecutive elements of the flattened array.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.ediff1d.html
#[pyfunction]
#[pyo3(signature = (ary, to_end=None, to_begin=None))]
pub fn ediff1d(
    py: Python<'_>,
    ary: &Obj<'_>,
    to_end: Option<&Obj<'_>>,
    to_begin: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (x, end, begin) = (arr(ary)?, opt(to_end)?, opt(to_begin)?);
    new(
        py,
        guard(py, "subtract", || {
            math_fn::ediff1d(&x, end.as_ref(), begin.as_ref())
        })?,
    )
}

/// The coordinates `v`; integers from the first of them, so that large ones lose no digits.
fn coordinates(v: &Obj<'_>) -> PyResult<Vec<f64>> {
    let a = arr(v)?;
    if !a.dtype().native().is_integer() {
        return floats(v);
    }
    let mut whole: Vec<i128> = Vec::with_capacity(a.len());
    guard(v.py(), "gradient", || {
        a.for_each_scalar(|_, s| {
            whole.push(match s {
                numers::Scalar::U64(v) => v.into(),
                s => s.to_i64().unwrap_or(0).into(),
            })
        })
    })?;
    Ok(whole.iter().map(|x| (x - whole[0]) as f64).collect())
}

/// The axes and the spacing along each of them of a call of `gradient`.
pub(crate) fn gradient_args(
    a: &Array,
    varargs: &Bound<'_, PyTuple>,
    axis: Option<&Obj<'_>>,
) -> PyResult<(Vec<isize>, Vec<Spacing>)> {
    let axes: Vec<isize> = match crate::array::axes_of(axis)? {
        Some(v) => v,
        None => (0..a.ndim() as isize).collect(),
    };
    let one = varargs.len() == 1 && arr(&varargs.get_item(0)?)?.ndim() == 0;
    if !matches!(varargs.len(), n if n == 0 || one || n == axes.len()) {
        return Err(PyTypeError::new_err("invalid number of arguments"));
    }
    let mut spacing = Vec::new();
    for v in varargs.iter() {
        spacing.push(match v.extract::<f64>() {
            Ok(d) => Spacing::Uniform(d),
            Err(_) => {
                if arr(&v)?.ndim() != 1 {
                    return Err(PyValueError::new_err(
                        "distances must be either scalars or 1d",
                    ));
                }
                Spacing::Coords(coordinates(&v)?)
            }
        });
    }
    if spacing.len() == 1 && axes.len() > 1 {
        let s = spacing[0].clone();
        spacing = vec![s; axes.len()];
    }
    if spacing.is_empty() {
        spacing = vec![Spacing::Uniform(1.0); axes.len()];
    }
    Ok((axes, spacing))
}

/// The gradient of an n-D array, by central differences.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.gradient.html
#[pyfunction]
#[pyo3(signature = (f, *varargs, axis=None, edge_order=1))]
pub fn gradient(
    py: Python<'_>,
    f: &Obj<'_>,
    varargs: &Bound<'_, PyTuple>,
    axis: Option<&Obj<'_>>,
    edge_order: usize,
) -> PyResult<Py<PyAny>> {
    let a = kept(f)?;
    let (axes, spacing) = gradient_args(&a, varargs, axis)?;
    let parts = guard(py, "gradient", || {
        math_fn::gradient(&a, &spacing, &axes, edge_order)
    })?;
    let parts = parts
        .into_iter()
        .map(|p| new(py, p))
        .collect::<PyResult<Vec<_>>>()?;
    if parts.len() == 1 {
        return Ok(parts.into_iter().next().expect("one"));
    }
    tuple(py, parts)
}

/// The integral along an axis by the composite trapezoidal rule.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.trapezoid.html
#[pyfunction]
#[pyo3(signature = (y, x=None, dx=1.0, axis=-1))]
pub fn trapezoid(
    py: Python<'_>,
    y: &Obj<'_>,
    x: Option<&Obj<'_>>,
    dx: f64,
    axis: isize,
) -> PyResult<Py<PyAny>> {
    let (ya, xa) = (arr(y)?, opt(x)?);
    new(
        py,
        guard(py, "add", || math_fn::trapezoid(&ya, xa.as_ref(), dx, axis))?,
    )
}

pub(crate) fn conv_mode(m: &Obj<'_>) -> PyResult<ConvolveMode> {
    if let Ok(i) = m.extract::<i64>() {
        return match i {
            0 => Ok(ConvolveMode::Valid),
            1 => Ok(ConvolveMode::Same),
            2 => Ok(ConvolveMode::Full),
            _ => Err(PyValueError::new_err(format!(
                "integer convolve/correlate mode must be 0, 1, or 2 (got {i})"
            ))),
        };
    }
    let m: String = m
        .extract()
        .map_err(|_| PyTypeError::new_err("convolve/correlate mode not understood"))?;
    Ok(match m.as_str() {
        "full" => ConvolveMode::Full,
        "same" => ConvolveMode::Same,
        "valid" => ConvolveMode::Valid,
        _ => {
            return Err(PyValueError::new_err(format!(
                "mode must be one of 'valid', 'same', or 'full' (got '{m}')"
            )));
        }
    })
}

/// The discrete linear convolution of two 1-D arrays.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.convolve.html
#[pyfunction]
#[pyo3(signature = (a, v, mode=ConvolveMode::Full))]
pub fn convolve(
    py: Python<'_>,
    a: &Obj<'_>,
    v: &Obj<'_>,
    #[pyo3(from_py_with = conv_mode)] mode: ConvolveMode,
) -> PyResult<Py<PyAny>> {
    let (x, y, m) = (arr(a)?, arr(v)?, mode);
    new(py, guard(py, "convolve", || math_fn::convolve(&x, &y, m))?)
}

/// The cross-correlation of two 1-D arrays.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.correlate.html
#[pyfunction]
#[pyo3(signature = (a, v, mode=ConvolveMode::Valid))]
pub fn correlate(
    py: Python<'_>,
    a: &Obj<'_>,
    v: &Obj<'_>,
    #[pyo3(from_py_with = conv_mode)] mode: ConvolveMode,
) -> PyResult<Py<PyAny>> {
    let (x, y, m) = (arr(a)?, arr(v)?, mode);
    new(
        py,
        guard(py, "correlate", || math_fn::correlate(&x, &y, m))?,
    )
}

/// The 1-D piecewise linear interpolant at the given points.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.interp.html
#[pyfunction]
#[pyo3(signature = (x, xp, fp, left=None, right=None, period=None))]
pub fn interp(
    py: Python<'_>,
    x: &Obj<'_>,
    xp: &Obj<'_>,
    fp: &Obj<'_>,
    left: Option<&Obj<'_>>,
    right: Option<&Obj<'_>>,
    period: Option<f64>,
) -> PyResult<Py<PyAny>> {
    for points in [xp, fp] {
        if arr(points)?.ndim() != 1 {
            return Err(PyValueError::new_err("Data points must be 1-D sequences"));
        }
    }
    let (xa, xp, values) = (arr(x)?, floats(xp)?, arr(fp)?);
    if values.dtype().is_complex() {
        let mut fp = Vec::with_capacity(values.len());
        guard(py, "interp", || {
            values.for_each_scalar(|_, s| fp.push(s.to_c128().expect("a complex array")))
        })?;
        let end = |o: Option<&Obj<'_>>| -> PyResult<Option<numers::Complex<f64>>> {
            let number = |o: &Obj<'_>| {
                infer(o)?.ok_or_else(|| PyTypeError::new_err("left and right must be numbers"))
            };
            let complex = |s: numers::Scalar| {
                s.to_c128()
                    .ok_or_else(|| PyTypeError::new_err("left and right must be numbers"))
            };
            o.map(number).transpose()?.map(complex).transpose()
        };
        let (left, right) = (end(left)?, end(right)?);
        let r = guard(py, "interp", || {
            math_fn::interp_complex(&xa, &xp, &fp, left, right, period)
        })?;
        return new(py, r);
    }
    let end = |o: Option<&Obj<'_>>| o.map(|o| o.extract::<f64>()).transpose();
    let (fp, left, right) = (floats(fp)?, end(left)?, end(right)?);
    new(
        py,
        guard(py, "interp", || {
            math_fn::interp(&xa, &xp, &fp, left, right, period)
        })?,
    )
}

/// Runs `f`, with NumPy's warning if there were no degrees of freedom to divide by.
fn covariance(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> PyResult<Array> {
    let (r, events) = capture(py, usize::MAX, f);
    if events
        .iter()
        .any(|e| e.flags.contains(numers::FpFlags::DIVIDE))
    {
        let msg = c"Degrees of freedom <= 0 for slice";
        PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), msg, 1)?;
    }
    if r.is_ok() {
        signal(py, "divide", events)?;
    }
    r.map_err(|e| crate::error::to_py(py, e, "divide"))
}

/// The covariance matrix of some variables.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.cov.html
#[pyfunction]
#[pyo3(signature = (m, y=None, rowvar=true, bias=false, ddof=None, fweights=None, aweights=None, *, dtype=None))]
#[allow(clippy::too_many_arguments)]
pub fn cov(
    py: Python<'_>,
    m: &Obj<'_>,
    y: Option<&Obj<'_>>,
    rowvar: bool,
    bias: bool,
    ddof: Option<&Obj<'_>>,
    fweights: Option<&Obj<'_>>,
    aweights: Option<&Obj<'_>>,
    dtype: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (x, ya) = (arr(m)?, opt(y)?);
    let ddof = match ddof {
        None => isize::from(!bias),
        Some(d) => {
            let d: f64 = d.extract()?;
            if d.fract() != 0.0 {
                return Err(PyValueError::new_err("ddof must be integer"));
            }
            d as isize
        }
    };
    let samples = match *x.shape() {
        [n] => n,
        [r, c] => {
            if rowvar {
                c
            } else {
                r
            }
        }
        _ => 1,
    };
    let weights = |w: Option<&Obj<'_>>, name: &str| -> PyResult<Option<Vec<f64>>> {
        let Some(w) = w else { return Ok(None) };
        let shape = arr(w)?.shape().to_vec();
        let v = floats(w)?;
        if name == "fweights" && v.iter().any(|x| x.fract() != 0.0) {
            return Err(PyTypeError::new_err("fweights must be integer"));
        }
        if shape.len() > 1 {
            return Err(PyRuntimeError::new_err(format!(
                "cannot handle multidimensional {name}"
            )));
        }
        if v.len() != samples {
            return Err(PyRuntimeError::new_err(format!(
                "incompatible numbers of samples and {name}"
            )));
        }
        if v.iter().any(|&x| x < 0.0) {
            return Err(PyValueError::new_err(format!("{name} cannot be negative")));
        }
        Ok(Some(v))
    };
    let (fw, aw) = (
        weights(fweights, "fweights")?,
        weights(aweights, "aweights")?,
    );
    let dtype = dtype_opt(dtype)?;
    let r = covariance(py, || {
        math_fn::cov(
            &x,
            ya.as_ref(),
            rowvar,
            ddof,
            fw.as_deref(),
            aw.as_deref(),
            dtype,
        )
    })?;
    // A 0-d result stays an array here, as in NumPy.
    Ok(Py::new(py, crate::array::PyArray::new(r))?.into_any())
}

/// The Pearson correlation coefficients of some variables.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.corrcoef.html
#[pyfunction]
#[pyo3(signature = (x, y=None, rowvar=true, *, dtype=None))]
pub fn corrcoef(
    py: Python<'_>,
    x: &Obj<'_>,
    y: Option<&Obj<'_>>,
    rowvar: bool,
    dtype: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let (xa, ya, dtype) = (arr(x)?, opt(y)?, dtype_opt(dtype)?);
    new(
        py,
        covariance(py, || math_fn::corrcoef(&xa, ya.as_ref(), rowvar, dtype))?,
    )
}

/// The indices of the bins each value falls in.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.digitize.html
#[pyfunction]
#[pyo3(signature = (x, bins, right=false))]
pub fn digitize(py: Python<'_>, x: &Obj<'_>, bins: &Obj<'_>, right: bool) -> PyResult<Py<PyAny>> {
    let (xa, b) = (arr(x)?, arr(bins)?);
    if b.dtype().native().is_complex() && !xa.dtype().native().is_complex() {
        return Err(PyTypeError::new_err("bins may not be complex"));
    }
    new(
        py,
        guard(py, "digitize", || math_fn::digitize(&xa, &b, right))?,
    )
}

/// [`guard`] that gives NumPy's warning if the estimator "stone" stopped at its limit.
fn binned<T: Send>(
    py: Python<'_>,
    op: &str,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> PyResult<T> {
    let (r, mut events) = crate::error::capture(py, 0, f);
    let all = events.len();
    events.retain(|e| e.op != "stone");
    if events.len() < all {
        let msg = c"The number of bins estimated may be suboptimal.";
        PyErr::warn(
            py,
            &py.get_type::<pyo3::exceptions::PyRuntimeWarning>(),
            msg,
            2,
        )?;
    }
    crate::error::signal(py, op, events)?;
    r.map_err(|e| crate::error::to_py(py, e, op))
}

/// The `bins=` argument: a count, an estimator name or the edges (held in `edges`).
fn bins_of<'a>(b: &Obj<'_>, edges: &'a mut Option<Array>) -> PyResult<Bins<'a>> {
    if let Ok(s) = b.cast::<PyString>() {
        return Ok(match s.to_str()? {
            "auto" => Bins::Auto,
            "fd" => Bins::Fd,
            "doane" => Bins::Doane,
            "scott" => Bins::Scott,
            "stone" => Bins::Stone,
            "rice" => Bins::Rice,
            "sturges" => Bins::Sturges,
            "sqrt" => Bins::Sqrt,
            other => {
                return Err(PyValueError::new_err(format!(
                    "'{other}' is not a valid estimator for `bins`"
                )));
            }
        });
    }
    if let Ok(n) = b.extract::<i64>() {
        return usize::try_from(n)
            .ok()
            .filter(|&n| n > 0)
            .map(Bins::Count)
            .ok_or_else(|| PyValueError::new_err("`bins` must be positive, when an integer"));
    }
    let a = arr(b)?;
    if a.ndim() == 0 {
        return Err(PyTypeError::new_err(
            "`bins` must be an integer, a string, or an array",
        ));
    }
    *edges = Some(a);
    Ok(Bins::Array(edges.as_ref().expect("just set")))
}

/// `a` in the dtype of the edges: a typed `range` counts, Python's numbers do not.
fn as_wide_as_range(py: Python<'_>, a: Array, range: Option<&Obj<'_>>) -> PyResult<Array> {
    let Some(r) = range.filter(|r| !r.is_none() && a.dtype().is_float()) else {
        return Ok(a);
    };
    let mut to = a.dtype();
    for end in r.try_iter()? {
        let end = end?;
        if !end.is_exact_instance_of::<PyFloat>() && !end.is_exact_instance_of::<PyInt>() {
            to = numers::promote_types(to, arr(&end)?.dtype())
                .map_err(|e| crate::error::to_py(py, e, "histogram"))?;
        }
    }
    match to == a.dtype() {
        true => Ok(a),
        false => guard(py, "histogram", || a.astype(to)),
    }
}

fn estimator_takes_no_weights(bins: Option<&Obj<'_>>, weights: Option<&Obj<'_>>) -> PyResult<()> {
    if weights.is_some_and(|w| !w.is_none()) && bins.is_some_and(|b| b.is_instance_of::<PyString>())
    {
        return Err(PyTypeError::new_err(
            "Automated estimation of the number of bins is not supported for weighted data",
        ));
    }
    Ok(())
}

/// The edges of `bins` equal bins over a range with `float128` ends, which [`range_of`] would round;
/// `None` for another range, or for bins that are given.
fn quad_edges(
    py: Python<'_>,
    x: &Array,
    bins: Bins<'_>,
    range: Option<&Obj<'_>>,
) -> PyResult<Option<Array>> {
    let Some(r) = range.filter(|r| !r.is_none()) else {
        return Ok(None);
    };
    if x.dtype() != numers::DType::F128 || matches!(bins, Bins::Array(_)) {
        return Ok(None);
    }
    let near = range_of(Some(r))?;
    let mut ends = Vec::with_capacity(2);
    for end in r.try_iter()? {
        ends.push(to_array(&end?, Some(numers::DType::F128))?.0);
    }
    binned(py, "histogram", || {
        // The other floats' edges for the checks, and for the number of bins.
        let edges = math_fn::histogram_bin_edges(x, bins, near)?;
        if ends[0].element_bytes() == ends[1].element_bytes() {
            return Ok(edges); // widened about the one point
        }
        let space = numers::create::Space {
            num: edges.len(),
            endpoint: true,
            dtype: None,
            axis: 0,
        };
        Ok(numers::create::linspace_arrays(&ends[0], &ends[1], space)?.0)
    })
    .map(Some)
}

fn range_of(r: Option<&Obj<'_>>) -> PyResult<Option<(f64, f64)>> {
    let Some(r) = r.filter(|r| !r.is_none()) else {
        return Ok(None);
    };
    let ends: Vec<f64> = sized(r)?;
    match ends[..] {
        [lo, hi] => Ok(Some((lo, hi))),
        _ => Err(PyValueError::new_err("range must have two elements")),
    }
}

/// The warning for booleans, which the core bins as `uint8`.
fn bool_input(py: Python<'_>, a: Array) -> PyResult<Array> {
    if a.dtype() == numers::DType::Bool {
        let msg = c"Converting input from bool to <class 'numpy.uint8'> for compatibility.";
        PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), msg, 1)?;
    }
    Ok(a)
}

/// The histogram of some data.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.histogram.html
#[pyfunction]
#[pyo3(signature = (a, bins=None, range=None, density=None, weights=None))]
pub fn histogram(
    py: Python<'_>,
    a: &Obj<'_>,
    bins: Option<&Obj<'_>>,
    range: Option<&Obj<'_>>,
    density: Option<bool>,
    weights: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    estimator_takes_no_weights(bins, weights)?;
    let x = as_wide_as_range(py, bool_input(py, arr(a)?)?, range)?;
    let mut held = None;
    let bins = match bins.filter(|b| !b.is_none()) {
        Some(b) => bins_of(b, &mut held)?,
        None => Bins::Count(10),
    };
    let quad = quad_edges(py, &x, bins, range)?;
    let bins = quad.as_ref().map_or(bins, Bins::Array);
    let (range, w) = (range_of(range)?, opt(weights)?);
    let (h, e) = binned(py, "histogram", || {
        math_fn::histogram(&x, bins, range, density.unwrap_or(false), w.as_ref())
    })?;
    tuple(py, vec![new(py, h)?, new(py, e)?])
}

/// The edges of the bins that histogram uses.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html
#[pyfunction]
#[pyo3(signature = (a, bins=None, range=None, weights=None))]
pub fn histogram_bin_edges(
    py: Python<'_>,
    a: &Obj<'_>,
    bins: Option<&Obj<'_>>,
    range: Option<&Obj<'_>>,
    weights: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    // Weights do not move the edges; only the estimators cannot take them.
    estimator_takes_no_weights(bins, weights)?;
    let x = as_wide_as_range(py, bool_input(py, arr(a)?)?, range)?;
    let mut held = None;
    let bins = match bins.filter(|b| !b.is_none()) {
        Some(b) => bins_of(b, &mut held)?,
        None => Bins::Count(10),
    };
    if let Some(edges) = quad_edges(py, &x, bins, range)? {
        return new(py, edges);
    }
    let range = range_of(range)?;
    new(
        py,
        binned(py, "histogram_bin_edges", || {
            math_fn::histogram_bin_edges(&x, bins, range)
        })?,
    )
}

/// `histogramdd(sample, bins)`, and `histogram2d` in Python.
#[pyfunction]
#[pyo3(signature = (sample, bins, range=None, density=false, weights=None))]
pub fn _histogramdd(
    py: Python<'_>,
    sample: &Obj<'_>,
    bins: &Obj<'_>,
    #[pyo3(from_py_with = sized)] range: Option<Vec<Option<Bound<'_, PyAny>>>>,
    density: bool,
    weights: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let table = sample.hasattr("shape")? && sample.getattr("shape")?.len()? == 2;
    let x = arr(sample)?;
    let xs = guard(py, "histogramdd", || {
        math_fn::histogramdd_coordinates(&x, table)
    })?;
    // One number of bins or estimator is for every coordinate.
    let bins: Vec<Bound<'_, PyAny>> =
        match bins.is_instance_of::<PyString>() || !bins.hasattr("__len__")? {
            true => vec![bins.clone(); xs.len()],
            false => bins.try_iter()?.collect::<PyResult<_>>()?,
        };
    let counts = bins
        .iter()
        .map(|b| {
            if b.is_instance_of::<PyString>() {
                return Ok(None);
            }
            let b = arr(b)?;
            Ok(match b.ndim() {
                0 => b.get_scalar(&[]).ok().and_then(|s| s.to_f64()),
                _ => None,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    guard(py, "histogramdd", || {
        math_fn::check_histogramdd_bins(xs.len(), &counts)
    })?;
    // `None` for one axis: the range of its samples.
    let range = match range {
        None => None,
        Some(all) => {
            if all.len() != xs.len() {
                return Err(PyValueError::new_err(
                    "range argument must have one entry per dimension",
                ));
            }
            let mut ends = Vec::with_capacity(all.len());
            for (r, x) in all.iter().zip(&xs) {
                ends.push(match range_of(r.as_ref())? {
                    Some(r) => r,
                    None => guard(py, "histogramdd", || {
                        let edges = math_fn::histogram_bin_edges(x, Bins::Count(1), None)?;
                        let at = |i| edges.get_scalar(&[i]).map(|s| s.to_f64().unwrap_or(0.0));
                        Ok((at(0)?, at(1)?))
                    })?,
                });
            }
            Some(ends)
        }
    };
    let mut held: Vec<Option<Array>> = vec![None; bins.len()];
    let mut specs = Vec::with_capacity(bins.len());
    for (b, slot) in bins.iter().zip(held.iter_mut()) {
        specs.push(bins_of(b, slot)?);
    }
    let w = opt(weights)?;
    let (h, edges) = binned(py, "histogramdd", || {
        math_fn::histogramdd(&xs, &specs, range.as_deref(), density, w.as_ref())
    })?;
    let edges = edges
        .into_iter()
        .map(|e| new(py, e))
        .collect::<PyResult<Vec<_>>>()?;
    tuple(
        py,
        vec![new(py, h)?, PyList::new(py, edges)?.into_any().unbind()],
    )
}
