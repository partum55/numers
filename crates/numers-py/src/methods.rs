//! `numers.Array` methods: reductions, sorting, shape and indexing helpers. Each forwards to one
//! core function (see the top of `array.rs`).
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyString, PyTuple};

use numers::reduce::{ReduceOptions, Reduction};
use numers::sort::{SearchSide, SortKind};
use numers::ufunc::Ufunc;
use numers::{Array, DType, IndexMode, Order};

use crate::array::{PyArray, axes_of, kept, reduction_axes, result};
use crate::convert::{c_axis, check_len, native, parse_order, sized, to_array};
use crate::dtype::to_dtype;
use crate::error::{check_imaginary, deprecated, guard, guard_sized, guard_view};
use crate::ffi::shared_mut;
use crate::scalar::{Operand, infer};

type Obj<'py> = Bound<'py, PyAny>;

fn inner(slf: &Bound<'_, PyArray>) -> Array {
    slf.borrow().inner.clone()
}

/// The array to compute with: in native byte order, a converted copy if it is not.
fn values(slf: &Bound<'_, PyArray>) -> PyResult<Array> {
    native(slf.py(), inner(slf))
}

fn view(slf: &Bound<'_, PyArray>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(PyArray::wrap_view(slf, a)?.into_any())
}

/// The result of a method of `slf`: `out` if given, else `r` as an array of its class.
fn done(
    slf: &Bound<'_, PyArray>,
    r: Array,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let given = out.is_some();
    let r = result(slf.py(), r, out)?;
    if given { Ok(r) } else { kept(slf, r) }
}

/// [`done`], where `r` is still to be copied into `out`.
fn done_into(
    slf: &Bound<'_, PyArray>,
    r: Array,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let given = out.is_some();
    let r = into_out(slf.py(), r, out)?;
    if given { Ok(r) } else { kept(slf, r) }
}

/// Whether `out` is of a kind that `a` does not cast to, which NumPy still allows with a warning.
fn warn_of_kind(a: &Array, out: &Option<Bound<'_, PyArray>>) -> PyResult<bool> {
    let Some(o) = out else { return Ok(false) };
    if numers::can_cast(
        a.dtype(),
        o.borrow().inner.dtype(),
        numers::Casting::SameKind,
    ) {
        return Ok(false);
    }
    deprecated(
        o.py(),
        "Implicit casting of output to a different kind is deprecated. In a future version, this \
         will result in an error. (Deprecated NumPy 2.5)",
    )?;
    Ok(true)
}

fn out_inner(out: &Option<Bound<'_, PyArray>>) -> Option<Array> {
    out.as_ref().map(|o| o.borrow().inner.clone())
}

/// `r` copied into `out` when one is given (for core functions without an `out`).
pub fn into_out(py: Python<'_>, r: Array, out: Option<Bound<'_, PyArray>>) -> PyResult<Py<PyAny>> {
    if let Some(o) = &out {
        let dst = o.borrow().inner.clone();
        no_numbers_in_text(r.dtype(), o)?;
        guard(py, "out", || numers::ufunc::assign(shared_mut(&dst), &r))?;
    }
    result(py, r, out)
}

/// NumPy has no loop that writes a number into a str/bytes `out`, so it refuses.
pub fn no_numbers_in_text(r: DType, out: &Bound<'_, PyArray>) -> PyResult<()> {
    let to = out.borrow().inner.dtype();
    if to.is_text() && !r.is_text() {
        return Err(PyTypeError::new_err(format!(
            "no loop writes dtype({}) into an out of dtype({})",
            r.repr_text(),
            to.repr_text()
        )));
    }
    // Nor one between times and numbers.
    if to.is_time() != r.is_time() {
        return Err(PyTypeError::new_err(format!(
            "Cannot cast ufunc output from dtype({}) to dtype({}) with casting rule 'same_kind'",
            r.repr_text(),
            to.repr_text()
        )));
    }
    Ok(())
}

pub fn dtype_opt(d: Option<&Obj<'_>>) -> PyResult<Option<DType>> {
    d.filter(|d| !d.is_none()).map(to_dtype).transpose()
}

/// The number `initial=`: a scalar, or a float128, which is none.
pub fn initial_of(o: &Obj<'_>) -> PyResult<(Option<numers::Scalar>, Option<numers::f128>)> {
    if let Some(a) = crate::scalar::float128_array(o)? {
        return Ok((None, a.to_vec::<numers::f128>().map(|v| v[0])));
    }
    match infer(o)? {
        Some(s) => Ok((Some(s), None)),
        None => Err(PyTypeError::new_err("initial must be a number")),
    }
}

#[allow(clippy::too_many_arguments)]
fn reduce(
    slf: &Bound<'_, PyArray>,
    what: Reduction,
    op: &str,
    axis: Option<&Obj<'_>>,
    dtype: Option<&Obj<'_>>,
    out: Option<Bound<'_, PyArray>>,
    keepdims: bool,
    ddof: f64,
    initial: Option<&Obj<'_>>,
    where_: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let py = slf.py();
    // NumPy reduces with the ufunc, which the `__array_ufunc__` of a subclass takes over.
    let ufunc = match what {
        Reduction::Sum => Some("add"),
        Reduction::Prod => Some("multiply"),
        Reduction::Max => Some("maximum"),
        Reduction::Min => Some("minimum"),
        Reduction::Any => Some("logical_or"),
        Reduction::All => Some("logical_and"),
        _ => None,
    };
    if let Some(name) = ufunc
        && crate::ufunc::takes_over(slf.as_any())
    {
        let kw = PyDict::new(py);
        kw.set_item("axis", axis)?;
        kw.set_item("dtype", dtype)?;
        kw.set_item("keepdims", keepdims)?;
        for (key, value) in [("initial", initial), ("where", where_)] {
            if let Some(v) = value {
                kw.set_item(key, v)?;
            }
        }
        if let Some(out) = out {
            kw.set_item("out", out)?;
        }
        let ufunc = py.import("numers")?.getattr(name)?;
        return Ok(ufunc.call_method("reduce", (slf,), Some(&kw))?.unbind());
    }
    let a = values(slf)?;
    let strict = matches!(what, Reduction::Mean | Reduction::Var | Reduction::Std);
    let axes = reduction_axes(py, axis, a.ndim(), strict)?;
    let (initial, quad) = match initial.filter(|i| !i.is_none()) {
        Some(i) => initial_of(i)?,
        None => (None, None),
    };
    let mask = match where_.filter(|w| !w.is_none()) {
        Some(w) => Some(to_array(w, Some(DType::Bool))?.0),
        None => None,
    };
    let o = out_inner(&out);
    let opts = ReduceOptions {
        keepdims,
        ddof,
        dtype: dtype_opt(dtype)?,
        out: o.as_ref().map(shared_mut),
        initial,
        where_: mask.as_ref(),
    };
    if let Some(d) = opts.dtype {
        check_imaginary(py, a.dtype(), d)?;
    }
    let r = guard_sized(py, op, a.len(), || {
        numers::reporting_casts("reduce", || match quad {
            Some(x) => numers::reduce::reduce_from(&a, what, axes.as_deref(), opts, x),
            None => numers::reduce::reduce_with(&a, what, axes.as_deref(), opts),
        })
    })
    .map_err(|e| no_identity(py, e, op))?;
    done(slf, r, out)
}

fn no_identity(py: Python<'_>, e: PyErr, op: &str) -> PyErr {
    if e.is_instance_of::<PyValueError>(py) && e.to_string().contains("nothing is given") {
        return PyValueError::new_err(format!(
            "zero-size array to reduction operation {op} which has no identity"
        ));
    }
    e
}

/// Writes `r`, the result of `op`, to `out` as a ufunc does: repeated along new or length-1 axes,
/// and cast if that is a `same_kind` cast. `which` tells several outputs apart (`" 1"`).
pub fn write_out(
    py: Python<'_>,
    r: &Array,
    out: &Bound<'_, PyArray>,
    op: &str,
    which: &str,
) -> PyResult<()> {
    no_numbers_in_text(r.dtype(), out)?;
    let dst = out.borrow().inner.clone();
    if !numers::can_cast(r.dtype(), dst.dtype(), numers::Casting::SameKind) {
        return Err(PyTypeError::new_err(format!(
            "Cannot cast ufunc '{op}' output{which} from dtype({}) to dtype({}) with casting \
             rule 'same_kind'",
            r.dtype().repr_text(),
            dst.dtype().repr_text()
        )));
    }
    let Ok(r) = r.broadcast_to(dst.shape()) else {
        return Err(PyValueError::new_err(format!(
            "non-broadcastable output operand with shape {} doesn't match the broadcast shape {}",
            crate::error::shape_text(dst.shape()),
            crate::error::shape_text(r.shape())
        )));
    };
    guard(py, op, || {
        numers::reporting_casts("cast", || numers::ufunc::assign(shared_mut(&dst), &r))
    })
}

fn truthy(o: Option<&Obj<'_>>) -> PyResult<Option<bool>> {
    o.filter(|o| !o.is_none())
        .map(|o| o.is_truthy())
        .transpose()
}

/// The sort that `kind=`, `stable=` and `descending=` ask for, and whether it is descending.
fn sort_args(
    kind: Option<&str>,
    order: Option<&Obj<'_>>,
    stable: Option<&Obj<'_>>,
    descending: Option<&Obj<'_>>,
) -> PyResult<(SortKind, bool)> {
    let parsed = sort_kind(kind, order)?;
    let (stable, descending) = (truthy(stable)?, truthy(descending)?);
    if kind.is_some() && (stable.is_some() || descending.is_some()) {
        return Err(PyValueError::new_err(
            "`kind` and keyword parameters can't be provided at the same time. Use only one of them.",
        ));
    }
    let kind = if stable == Some(true) {
        SortKind::Stable
    } else {
        parsed
    };
    Ok((kind, descending == Some(true)))
}

/// Whether a partition with these arguments is descending.
fn partition_args(kind: Option<&str>, descending: Option<&Obj<'_>>) -> PyResult<bool> {
    let descending = truthy(descending)?;
    if kind.is_some() && descending.is_some() {
        return Err(PyValueError::new_err(
            "`kind` and keyword parameters can't be provided at the same time. Use only one of them.",
        ));
    }
    Ok(descending == Some(true))
}

/// `a` with the fields of `order=` first, for sorting records by them.
fn ordered(a: Array, order: Option<&Obj<'_>>) -> PyResult<Array> {
    let Some(order) = order.filter(|o| !o.is_none()) else {
        return Ok(a);
    };
    if a.dtype().fields().is_none() {
        return Err(PyValueError::new_err(
            "Cannot specify order when the array has no fields.",
        ));
    }
    let names: Vec<String> = match order.extract::<String>() {
        Ok(one) => vec![one],
        Err(_) => sized(order)?,
    };
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    guard(order.py(), "sort", || {
        numers::structured::order_fields(&a, &names)
    })
}

fn sort_kind(kind: Option<&str>, _order: Option<&Obj<'_>>) -> PyResult<SortKind> {
    // NumPy reads the first letter only: 'quick', 'quicksort' and 'Q' are the same.
    let k = kind.unwrap_or("quicksort");
    Ok(match k.as_bytes().first().map(u8::to_ascii_lowercase) {
        Some(b'q') => SortKind::Quicksort,
        Some(b'm') => SortKind::Mergesort,
        Some(b'h') => SortKind::Heapsort,
        Some(b's') => SortKind::Stable,
        _ => {
            return Err(PyValueError::new_err(format!(
                "sort kind must be one of 'quick', 'heap', or 'stable' (got '{k}')"
            )));
        }
    })
}

/// `obj` as indices, the way NumPy reads them in `take`, `put` and `choose`: arrays must be of
/// integers (or booleans), while the numbers of a list are cut to integers.
pub fn index_array(obj: &Obj<'_>) -> PyResult<Array> {
    let py = obj.py();
    let a = to_array(obj, None)?.0;
    if a.dtype().is_signed() {
        return Ok(a);
    }
    let exact = a.dtype().is_integer() || a.dtype().is_bool();
    if a.dtype().is_complex() || !exact && obj.is_instance_of::<PyArray>() {
        return Err(crate::error::cast_error(
            a.dtype(),
            numers::INTP,
            "same_kind",
        ));
    }
    guard(py, "astype", || a.astype(numers::INTP))
}

/// The arrays `objs` in their common dtype, in which Python numbers are weak (NEP 50): those that
/// do not fit it are an `OverflowError`.
pub fn common_arrays(py: Python<'_>, objs: &[Obj<'_>]) -> PyResult<Vec<Array>> {
    let mut arrays = Vec::with_capacity(objs.len());
    let mut ops = Vec::with_capacity(objs.len());
    for o in objs {
        let a = to_array(o, None)?.0;
        ops.push(crate::misc::weak_operand(o, a.dtype())?);
        arrays.push(a);
    }
    if ops.is_empty() {
        return Ok(arrays);
    }
    let dtype =
        numers::dtype::result_type(&ops).map_err(|e| crate::error::to_py(py, e, "result_type"))?;
    for op in &ops {
        if let numers::dtype::Operand::Int(v) = *op
            && dtype.is_integer()
            && !dtype.holds_int(v)
        {
            return Err(PyOverflowError::new_err(format!(
                "Python integer {v} out of bounds for {}",
                dtype.name()
            )));
        }
    }
    guard(py, "astype", || {
        arrays.iter().map(|a| a.astype(dtype)).collect()
    })
}

/// A bound of `clip`. A Python integer past the range of an integer array bounds nothing on one side
/// (`None`) and is an `OverflowError` on the other.
fn clip_bound(b: Option<&Obj<'_>>, a: &Array, upper: bool) -> PyResult<Option<Operand>> {
    let Some(b) = b.filter(|b| !b.is_none()) else {
        return Ok(None);
    };
    if b.is_exact_instance_of::<PyInt>() {
        if a.dtype().is_integer()
            && let Ok(info) = a.dtype().iinfo()
        {
            if if upper {
                b.ge(info.max)?
            } else {
                b.le(info.min)?
            } {
                return Ok(None);
            }
            if b.lt(info.min)? || b.gt(info.max)? {
                return Err(PyOverflowError::new_err(format!(
                    "Python integer {b} out of bounds for {}",
                    a.dtype().name()
                )));
            }
        } else if b.extract::<i64>().is_err() {
            return Ok(Some(Operand::Float(b.extract()?)));
        }
    }
    Operand::of(b)?
        .ok_or_else(|| PyTypeError::new_err("clip bounds must be numbers or arrays"))
        .map(Some)
}

/// `r` into `out`, which must have its shape (`what` names the function in the message).
fn exact_out(
    slf: &Bound<'_, PyArray>,
    r: Array,
    out: Option<Bound<'_, PyArray>>,
    what: &str,
) -> PyResult<Py<PyAny>> {
    if out_inner(&out).is_some_and(|o| o.shape() != r.shape()) {
        return Err(PyValueError::new_err(format!(
            "output array does not match result of {what}"
        )));
    }
    done_into(slf, r, out)
}

pub fn index_mode(mode: &str) -> PyResult<IndexMode> {
    Ok(match mode {
        "raise" => IndexMode::Raise,
        "wrap" => IndexMode::Wrap,
        "clip" => IndexMode::Clip,
        m => {
            return Err(PyValueError::new_err(format!(
                "clipmode must be one of 'clip', 'raise', or 'wrap' (got '{m}')"
            )));
        }
    })
}

fn kth_of(kth: &Obj<'_>, kind: Option<&str>) -> PyResult<Vec<isize>> {
    if let Some(kind) = kind
        && kind != "introselect"
    {
        return Err(PyValueError::new_err(format!(
            "select kind must be 'introselect' (got '{kind}')"
        )));
    }
    check_len(kth)?;
    kth.extract::<isize>()
        .map(|k| vec![k])
        .or_else(|_| kth.extract())
        .map_err(|_| PyTypeError::new_err("Partition index must be integer"))
}

fn layout_order(a: &Array, order: &str) -> PyResult<Order> {
    Ok(match parse_order(Some(order))? {
        numers::CopyOrder::F => Order::F,
        numers::CopyOrder::A if a.is_f_contiguous() && !a.is_c_contiguous() => Order::F,
        numers::CopyOrder::K => numers::shape::memory_order(a).unwrap_or(Order::C),
        _ => Order::C,
    })
}

macro_rules! reduction {
    ($name:ident, $doc:literal, $what:expr, $op:literal) => {
        #[pymethods]
        impl PyArray {
            #[doc = $doc]
            #[doc = ""]
            #[doc = concat!("See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.", stringify!($name), ".html")]
            #[pyo3(signature = (axis=None, dtype=None, out=None, keepdims=false, initial=None, r#where=None))]
            #[allow(clippy::too_many_arguments)]
            fn $name(
                slf: &Bound<'_, Self>,
                axis: Option<&Obj<'_>>,
                dtype: Option<&Obj<'_>>,
                out: Option<Bound<'_, PyArray>>,
                keepdims: bool,
                initial: Option<&Obj<'_>>,
                r#where: Option<&Obj<'_>>,
            ) -> PyResult<Py<PyAny>> {
                reduce(slf, $what, $op, axis, dtype, out, keepdims, 0.0, initial, r#where)
            }
        }
    };
}

reduction!(
    sum,
    "The sum of the elements along the given axes.",
    Reduction::Sum,
    "reduce"
);
reduction!(
    prod,
    "The product of the elements along the given axes.",
    Reduction::Prod,
    "reduce"
);

macro_rules! extreme {
    ($name:ident, $doc:literal, $what:expr, $op:literal) => {
        #[pymethods]
        impl PyArray {
            #[doc = $doc]
            #[doc = ""]
            #[doc = concat!("See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.", stringify!($name), ".html")]
            #[pyo3(signature = (axis=None, out=None, keepdims=false, initial=None, r#where=None))]
            fn $name(
                slf: &Bound<'_, Self>,
                axis: Option<&Obj<'_>>,
                out: Option<Bound<'_, PyArray>>,
                keepdims: bool,
                initial: Option<&Obj<'_>>,
                r#where: Option<&Obj<'_>>,
            ) -> PyResult<Py<PyAny>> {
                reduce(
                    slf, $what, $op, axis, None, out, keepdims, 0.0, initial, r#where,
                )
            }
        }
    };
}

extreme!(
    max,
    "The maximum along the given axes.",
    Reduction::Max,
    "maximum"
);
extreme!(
    min,
    "The minimum along the given axes.",
    Reduction::Min,
    "minimum"
);

macro_rules! logical {
    ($name:ident, $doc:literal, $what:expr, $op:literal) => {
        #[pymethods]
        impl PyArray {
            #[doc = $doc]
            #[doc = ""]
            #[doc = concat!("See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.", stringify!($name), ".html")]
            #[pyo3(signature = (axis=None, out=None, keepdims=false, *, r#where=None))]
            fn $name(
                slf: &Bound<'_, Self>,
                axis: Option<&Obj<'_>>,
                out: Option<Bound<'_, PyArray>>,
                keepdims: bool,
                r#where: Option<&Obj<'_>>,
            ) -> PyResult<Py<PyAny>> {
                reduce(
                    slf, $what, $op, axis, None, out, keepdims, 0.0, None, r#where,
                )
            }
        }
    };
}

logical!(
    any,
    "Whether any element along the given axes is true.",
    Reduction::Any,
    "logical_or"
);
logical!(
    all,
    "Whether all elements along the given axes are true.",
    Reduction::All,
    "logical_and"
);

/// `x`, or its data where it is an array: a masked array takes ufuncs itself.
fn plain<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    Ok(match x.cast::<PyArray>() {
        Ok(a) => Bound::new(x.py(), PyArray::new(a.borrow().inner.clone()))?.into_any(),
        Err(_) => x.clone(),
    })
}

macro_rules! moment {
    ($name:ident, $doc:literal, $what:expr) => {
        #[pymethods]
        impl PyArray {
            #[doc = $doc]
            #[doc = ""]
            #[doc = concat!("See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.", stringify!($name), ".html")]
            #[pyo3(signature = (axis=None, dtype=None, out=None, ddof=0.0, keepdims=false, *, r#where=None, mean=None))]
            #[allow(clippy::too_many_arguments)]
            fn $name(
                slf: &Bound<'_, Self>,
                axis: Option<&Obj<'_>>,
                dtype: Option<&Obj<'_>>,
                out: Option<Bound<'_, PyArray>>,
                ddof: f64,
                keepdims: bool,
                r#where: Option<&Obj<'_>>,
                mean: Option<&Obj<'_>>,
            ) -> PyResult<Py<PyAny>> {
                let Some(mean) = mean.filter(|m| !m.is_none()) else {
                    return reduce(slf, $what, "divide", axis, dtype, out, keepdims, ddof, None, r#where);
                };
                let py = slf.py();
                let a = values(slf)?;
                // `a - mean` as the ufunc takes it: a Python number keeps the precision of `a`.
                let args = [&plain(slf.as_any())?, &plain(mean)?];
                let dev = crate::array::ufunc(py, Ufunc::Subtract, &args, None)?
                    .ok_or_else(|| crate::error::unsupported(crate::error::repr(mean)))?;
                let dev = to_array(dev.bind(py), None)?.0;
                let axes = reduction_axes(py, axis, a.ndim(), true)?;
                let mask = match r#where.filter(|w| !w.is_none()) {
                    Some(w) => Some(to_array(w, Some(DType::Bool))?.0),
                    None => None,
                };
                let o = out_inner(&out);
                let opts = ReduceOptions {
                    keepdims,
                    ddof,
                    dtype: dtype_opt(dtype)?,
                    out: o.as_ref().map(shared_mut),
                    where_: mask.as_ref(),
                    ..Default::default()
                };
                let (r, bad) = guard_sized(py, "divide", a.len(), || {
                    numers::reduce::moment_about(&a, &dev, $what, axes.as_deref(), opts)
                })?;
                if bad {
                    PyErr::warn(
                        py,
                        &py.get_type::<pyo3::exceptions::PyRuntimeWarning>(),
                        c"Degrees of freedom <= 0 for slice",
                        1,
                    )?;
                }
                done(slf, r, out)
            }
        }
    };
}

moment!(var, "The variance along the given axes.", Reduction::Var);
moment!(
    std,
    "The standard deviation along the given axes.",
    Reduction::Std
);

macro_rules! arg_extreme {
    ($name:ident, $doc:literal, $what:expr, $op:literal) => {
        #[pymethods]
        impl PyArray {
            #[doc = $doc]
            #[doc = ""]
            #[doc = concat!("See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.", stringify!($name), ".html")]
            #[pyo3(signature = (axis=None, out=None, *, keepdims=false))]
            fn $name(
                slf: &Bound<'_, Self>,
                #[pyo3(from_py_with = c_axis)] axis: Option<isize>,
                out: Option<Bound<'_, PyArray>>,
                keepdims: bool,
            ) -> PyResult<Py<PyAny>> {
                let a = values(slf)?;
                let o = out_inner(&out);
                let safe = numers::Casting::Safe;
                if let Some(o) = o.as_ref()
                    && !numers::can_cast(o.dtype(), numers::INTP, safe)
                {
                    return Err(crate::error::cast_error(o.dtype(), numers::INTP, "safe"));
                }
                // A narrower `out` gets the indices when they are known.
                let narrow = o.clone().filter(|o| o.dtype().native() != numers::INTP);
                let o = o.filter(|_| narrow.is_none());
                let opts = ReduceOptions {
                    keepdims,
                    out: o.as_ref().map(shared_mut),
                    ..Default::default()
                };
                let ndim = a.ndim();
                let r = guard(slf.py(), $op, || match axis {
                    Some(ax) => numers::reduce::reduce_with(&a, $what, Some(&[ax]), opts),
                    // The flat index: over the C-order ravel, kept as ndim ones.
                    None => {
                        // `keepdims` with `out`: `out` holds one element in `ndim` axes of 1.
                        let one = match o.as_ref() {
                            Some(o) if keepdims => {
                                if o.shape() != vec![1; ndim] {
                                    return Err(numers::Error::ShapeMismatch);
                                }
                                o.reshape(&[])
                            }
                            o => o.cloned(),
                        };
                        let opts = ReduceOptions {
                            keepdims: false,
                            out: one.as_ref().map(shared_mut),
                            ..opts
                        };
                        let r = numers::reduce::reduce_with(
                            &a.ravel(Order::C)?,
                            $what,
                            Some(&[0]),
                            opts,
                        )?;
                        if keepdims {
                            r.expand_dims(&(0..ndim as isize).collect::<Vec<_>>())
                        } else {
                            Ok(r)
                        }
                    }
                })
                .map_err(|e| {
                    match e.value(slf.py()).to_string() == "nothing is given" {
                        true => PyValueError::new_err(format!(
                            "attempt to get {} of an empty sequence",
                            $op
                        )),
                        false => e,
                    }
                })?;
                if let Some(narrow) = narrow {
                    guard(slf.py(), $op, || {
                        if narrow.shape() != r.shape() {
                            return Err(numers::Error::ShapeMismatch);
                        }
                        let r = r.astype(narrow.dtype())?;
                        numers::ufunc::assign(shared_mut(&narrow), &r)
                    })?;
                }
                match r.ndim() {
                    0 => result(slf.py(), r, out), // a scalar for every class
                    _ => done(slf, r, out),
                }
            }
        }
    };
}

arg_extreme!(
    argmax,
    "The indices of the maximum values along an axis.",
    Reduction::Argmax,
    "argmax"
);
arg_extreme!(
    argmin,
    "The indices of the minimum values along an axis.",
    Reduction::Argmin,
    "argmin"
);

macro_rules! cumulative {
    ($name:ident, $doc:literal, $f:path, $op:literal) => {
        #[pymethods]
        impl PyArray {
            #[doc = $doc]
            #[doc = ""]
            #[doc = concat!("See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.", stringify!($name), ".html")]
            #[pyo3(signature = (axis=None, dtype=None, out=None))]
            fn $name(
                slf: &Bound<'_, Self>,
                #[pyo3(from_py_with = c_axis)] axis: Option<isize>,
                dtype: Option<&Obj<'_>>,
                out: Option<Bound<'_, PyArray>>,
            ) -> PyResult<Py<PyAny>> {
                let (a, dtype, o) = (values(slf)?, dtype_opt(dtype)?, out_inner(&out));
                if let Some(d) = dtype {
                    check_imaginary(slf.py(), a.dtype(), d)?;
                }
                if let Some(o) = &o {
                    let flat = [a.len()];
                    let shape = if axis.is_none() { &flat } else { a.shape() };
                    if o.shape() != shape {
                        return Err(PyValueError::new_err(
                            "provided out is the wrong size for the accumulation.",
                        ));
                    }
                }
                let r = guard(slf.py(), $op, || {
                    numers::reporting_casts($op, || $f(&a, axis, dtype, o.as_ref().map(shared_mut)))
                })?;
                done(slf, r, out)
            }
        }
    };
}

cumulative!(
    cumsum,
    "The cumulative sum along an axis.",
    numers::reduce::cumsum,
    "accumulate"
);
cumulative!(
    cumprod,
    "The cumulative product along an axis.",
    numers::reduce::cumprod,
    "accumulate"
);

#[pymethods]
impl PyArray {
    /// The mean along the given axes.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.mean.html
    #[pyo3(signature = (axis=None, dtype=None, out=None, keepdims=false, *, r#where=None))]
    fn mean(
        slf: &Bound<'_, Self>,
        axis: Option<&Obj<'_>>,
        dtype: Option<&Obj<'_>>,
        out: Option<Bound<'_, PyArray>>,
        keepdims: bool,
        r#where: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        reduce(
            slf,
            Reduction::Mean,
            "divide",
            axis,
            dtype,
            out,
            keepdims,
            0.0,
            None,
            r#where,
        )
    }

    /// Sorts the array in place along an axis.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.sort.html
    #[pyo3(signature = (axis=-1, kind=None, order=None, *, stable=None, descending=None))]
    fn sort(
        slf: &Bound<'_, Self>,
        axis: isize,
        kind: Option<&str>,
        order: Option<&Obj<'_>>,
        stable: Option<&Obj<'_>>,
        descending: Option<&Obj<'_>>,
    ) -> PyResult<()> {
        let a = ordered(inner(slf), order)?;
        let (kind, descending) = sort_args(kind, order, stable, descending)?;
        guard_sized(slf.py(), "sort", a.len(), || match descending {
            true => numers::sort::sort_descending_in_place(shared_mut(&a), axis, kind),
            false => shared_mut(&a).sort_in_place(axis, kind),
        })
    }

    /// The indices that sort the array along an axis.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.argsort.html
    #[pyo3(signature = (axis=Some(-1), kind=None, order=None, *, stable=None, descending=None))]
    fn argsort(
        slf: &Bound<'_, Self>,
        axis: Option<isize>,
        kind: Option<&str>,
        order: Option<&Obj<'_>>,
        stable: Option<&Obj<'_>>,
        descending: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let a = ordered(values(slf)?, order)?;
        let (kind, descending) = sort_args(kind, order, stable, descending)?;
        let r = guard_sized(slf.py(), "argsort", a.len(), || match descending {
            true => numers::sort::argsort_descending(&a, axis, kind),
            false => a.argsort(axis, kind),
        })?;
        done(slf, r, None)
    }

    /// Partially sorts the array in place so that the kth element is where a sort puts it.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.partition.html
    #[pyo3(signature = (kth, axis=-1, kind=None, order=None, *, descending=None))]
    fn partition(
        slf: &Bound<'_, Self>,
        kth: &Obj<'_>,
        axis: isize,
        kind: Option<&str>,
        order: Option<&Obj<'_>>,
        descending: Option<&Obj<'_>>,
    ) -> PyResult<()> {
        let (a, kth) = (ordered(inner(slf), order)?, kth_of(kth, kind)?);
        let descending = partition_args(kind, descending)?;
        guard_sized(slf.py(), "partition", a.len(), || match descending {
            true => numers::sort::partition_descending_in_place(shared_mut(&a), &kth, axis),
            false => shared_mut(&a).partition_in_place(&kth, axis),
        })
    }

    /// The indices that partition the array around the kth element.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.argpartition.html
    #[pyo3(signature = (kth, axis=Some(-1), kind=None, order=None, *, descending=None))]
    fn argpartition(
        slf: &Bound<'_, Self>,
        kth: &Obj<'_>,
        axis: Option<isize>,
        kind: Option<&str>,
        order: Option<&Obj<'_>>,
        descending: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (a, kth) = (ordered(values(slf)?, order)?, kth_of(kth, kind)?);
        let descending = partition_args(kind, descending)?;
        let r = guard_sized(slf.py(), "argpartition", a.len(), || match descending {
            true => numers::sort::argpartition_descending(&a, &kth, axis),
            false => a.argpartition(&kth, axis),
        })?;
        done(slf, r, None)
    }

    /// The indices where values go into this sorted 1-D array to keep it sorted.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.searchsorted.html
    #[pyo3(signature = (v, side="left", sorter=None))]
    fn searchsorted(
        slf: &Bound<'_, Self>,
        v: &Obj<'_>,
        side: &str,
        sorter: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let side = match side {
            "left" | "l" => SearchSide::Left,
            "right" | "r" => SearchSide::Right,
            s => {
                return Err(PyValueError::new_err(format!(
                    "search side must be 'left' or 'right' (got '{s}')"
                )));
            }
        };
        let (a, v) = (values(slf)?, to_array(v, None)?.0);
        let sorter = sorter
            .filter(|s| !s.is_none())
            .map(|s| to_array(s, None).map(|x| x.0))
            .transpose()?;
        let r = guard(slf.py(), "searchsorted", || {
            numers::sort::searchsorted_with_sorter(&a, &v, side, sorter.as_ref())
        })?;
        result(slf.py(), r, None)
    }

    /// The array with its values limited to [min, max].
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.clip.html
    #[pyo3(signature = (min=None, max=None, out=None, *, casting=None))]
    fn clip(
        slf: &Bound<'_, Self>,
        min: Option<&Obj<'_>>,
        max: Option<&Obj<'_>>,
        out: Option<Bound<'_, PyArray>>,
        casting: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        if let (Some(rule), Some(o)) = (casting, &out) {
            let r = Self::clip(slf, min, max, None, None)?;
            let r = to_array(r.bind(slf.py()), None)?.0;
            let to = o.borrow().inner.dtype();
            let parsed = numers::Casting::parse(rule)
                .map_err(|e| crate::error::to_py(slf.py(), e, "clip"))?;
            if !numers::can_cast(r.dtype(), to, parsed) {
                return Err(crate::error::cast_error(r.dtype(), to, rule));
            }
            return done_into(slf, r, out);
        }
        let (a, o) = (values(slf)?, out_inner(&out));
        let (lo, hi) = (clip_bound(min, &a, false)?, clip_bound(max, &a, true)?);
        let r = crate::error::run(slf.py(), "clip", || {
            a.clip(
                lo.as_ref().map(|l| l.input(None)),
                hi.as_ref().map(|h| h.input(None)),
                o.as_ref().map(shared_mut),
            )
        })?;
        match r {
            // `out` cannot take the dtype of the result, or overlaps itself.
            Err(numers::Error::InvalidValue) if out.is_some() && casting.is_none() => {
                Self::clip(slf, min, max, out, Some("same_kind"))
            }
            r => {
                let r = r.map_err(|e| crate::error::to_py(slf.py(), e, "clip"))?;
                done(slf, r, out)
            }
        }
    }

    /// The array rounded to the given number of decimals.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.round.html
    #[pyo3(signature = (decimals=0, out=None))]
    fn round(
        slf: &Bound<'_, Self>,
        decimals: i32,
        out: Option<Bound<'_, PyArray>>,
    ) -> PyResult<Py<PyAny>> {
        let a = values(slf)?;
        let r = guard(slf.py(), "multiply", || {
            numers::math_fn::round(&a, decimals)
        })?;
        done_into(slf, r, out)
    }

    /// The array flattened to 1-D, a view where possible.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.ravel.html
    #[pyo3(signature = (order="C"))]
    fn ravel(slf: &Bound<'_, Self>, order: &str) -> PyResult<Py<PyAny>> {
        let a = inner(slf);
        let order = layout_order(&a, order)?;
        // A view, for which nothing is computed.
        let flat = match order {
            Order::C => a.is_c_contiguous(),
            Order::F => a.is_f_contiguous(),
        };
        let r = match flat {
            true => guard_view(slf.py(), "ravel", || a.ravel(order))?,
            false => guard_sized(slf.py(), "ravel", a.len(), || a.ravel(order))?,
        };
        view(slf, r)
    }

    /// A 1-D copy of the array.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flatten.html
    #[pyo3(signature = (order="C"))]
    fn flatten(slf: &Bound<'_, Self>, order: &str) -> PyResult<Py<PyAny>> {
        let a = inner(slf);
        let order = layout_order(&a, order)?;
        let flat = guard_sized(slf.py(), "flatten", a.len(), || a.try_flatten(order))?;
        done(slf, flat, None)
    }

    /// The array without its axes of length one.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.squeeze.html
    #[pyo3(signature = (axis=None))]
    fn squeeze(slf: &Bound<'_, Self>, axis: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        let (a, axes) = (inner(slf), axes_of(axis)?);
        // As NumPy, an array with nothing to squeeze is its own result.
        if axes.is_none() && !a.shape().contains(&1) {
            return Ok(slf.clone().into_any().unbind());
        }
        view(
            slf,
            guard_view(slf.py(), "squeeze", || a.squeeze(axes.as_deref()))?,
        )
    }

    /// A view with two axes interchanged.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.swapaxes.html
    fn swapaxes(slf: &Bound<'_, Self>, axis1: isize, axis2: isize) -> PyResult<Py<PyAny>> {
        let a = inner(slf);
        view(
            slf,
            guard_view(slf.py(), "swapaxes", || a.swapaxes(axis1, axis2))?,
        )
    }

    /// The given diagonal of the array.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.diagonal.html
    #[pyo3(signature = (offset=0, axis1=0, axis2=1))]
    fn diagonal(
        slf: &Bound<'_, Self>,
        offset: isize,
        axis1: isize,
        axis2: isize,
    ) -> PyResult<Py<PyAny>> {
        let a = inner(slf);
        view(
            slf,
            guard_view(slf.py(), "diagonal", || {
                numers::linalg::diagonal(&a, offset, axis1, axis2)
            })?,
        )
    }

    /// The sum along the diagonal.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.trace.html
    #[pyo3(signature = (offset=0, axis1=0, axis2=1, dtype=None, out=None))]
    fn trace(
        slf: &Bound<'_, Self>,
        offset: isize,
        axis1: isize,
        axis2: isize,
        dtype: Option<&Obj<'_>>,
        out: Option<Bound<'_, PyArray>>,
    ) -> PyResult<Py<PyAny>> {
        let (a, dtype) = (values(slf)?, dtype_opt(dtype)?);
        let r = guard_sized(slf.py(), "trace", a.len(), || {
            numers::linalg::trace(&a, offset, axis1, axis2, dtype)
        })?;
        match r.ndim() {
            0 => into_out(slf.py(), r, out), // a scalar for every class
            _ => done_into(slf, r, out),
        }
    }

    /// The dot product with another array.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.dot.html
    #[pyo3(signature = (b, out=None))]
    fn dot(
        slf: &Bound<'_, Self>,
        b: &Obj<'_>,
        out: Option<Bound<'_, PyArray>>,
    ) -> PyResult<Py<PyAny>> {
        let (a, b) = (values(slf)?, to_array(b, None)?.0);
        crate::linalg::warn_interleaved(slf.py(), &a, &b)?;
        let work = a
            .len()
            .saturating_mul(b.len().min(a.shape().last().copied().unwrap_or(1)));
        let r = guard_sized(slf.py(), "dot", work, || numers::linalg::dot(&a, &b))?;
        done_into(slf, r, out)
    }

    /// The complex conjugate, element-wise.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.conj.html
    #[pyo3(signature = (out=None, /))]
    fn conj(slf: &Bound<'_, Self>, out: Option<Bound<'_, PyArray>>) -> PyResult<Py<PyAny>> {
        let a = values(slf)?;
        // As in NumPy, an array of real numbers is its own conjugate.
        if out.is_none() && a.dtype().is_numeric() && !a.dtype().is_complex() {
            return Ok(slf.clone().into_any().unbind());
        }
        let r = guard_sized(slf.py(), "conjugate", a.len(), || {
            numers::complex::conj(&a, None)
        })?;
        // As the ufunc writes it: broadcast to `out`, and a `same_kind` cast only.
        if let Some(o) = &out {
            write_out(slf.py(), &r, o, "conjugate", "")?;
        }
        done(slf, r, out)
    }

    /// The complex conjugate, element-wise.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.conjugate.html
    #[pyo3(signature = (out=None, /))]
    fn conjugate(slf: &Bound<'_, Self>, out: Option<Bound<'_, PyArray>>) -> PyResult<Py<PyAny>> {
        Self::conj(slf, out)
    }

    /// The elements at the given indices.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.take.html
    #[pyo3(signature = (indices, axis=None, out=None, mode="raise"))]
    fn take(
        slf: &Bound<'_, Self>,
        indices: &Obj<'_>,
        #[pyo3(from_py_with = c_axis)] axis: Option<isize>,
        out: Option<Bound<'_, PyArray>>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let (a, idx, mode) = (inner(slf), index_array(indices)?, index_mode(mode)?);
        warn_of_kind(&a, &out)?;
        let r = guard_sized(slf.py(), "take", a.len(), || {
            numers::index::take_with(&a, &idx, axis, mode)
        })?;
        exact_out(slf, r, out, "ndarray.take")
    }

    /// Sets the elements at the given flat indices to values.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.put.html
    #[pyo3(signature = (indices, values, mode="raise"))]
    fn put(slf: &Bound<'_, Self>, indices: &Obj<'_>, values: &Obj<'_>, mode: &str) -> PyResult<()> {
        let (a, idx) = (inner(slf), index_array(indices)?);
        let vals = to_array(values, Some(a.dtype()))?.0;
        let mode = index_mode(mode)?;
        guard_sized(slf.py(), "put", idx.len(), || {
            numers::manip::put(shared_mut(&a), &idx, &vals, mode)
        })
    }

    /// The array with each element repeated.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.repeat.html
    #[pyo3(signature = (repeats, axis=None))]
    fn repeat(
        slf: &Bound<'_, Self>,
        repeats: &Obj<'_>,
        #[pyo3(from_py_with = c_axis)] axis: Option<isize>,
    ) -> PyResult<Py<PyAny>> {
        let a = inner(slf);
        let reps: Vec<i64> = repeats
            .extract::<i64>()
            .map(|r| vec![r])
            .or_else(|_| sized(repeats))?;
        let reps = reps
            .into_iter()
            .map(|r| {
                usize::try_from(r)
                    .map_err(|_| PyValueError::new_err("repeats may not contain negative values."))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let most = reps.iter().copied().max().unwrap_or(0);
        let work = a.len().saturating_mul(most).max(a.len());
        let r = guard_sized(slf.py(), "repeat", work, || a.repeat(&reps, axis))?;
        done(slf, r, None)
    }

    /// An array built from a list of choices, picked by this index array.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.choose.html
    #[pyo3(signature = (*choices, out=None, mode="raise"))]
    fn choose(
        slf: &Bound<'_, Self>,
        choices: &Bound<'_, pyo3::types::PyTuple>,
        out: Option<Bound<'_, PyArray>>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let a = index_array(slf.as_any())?;
        // One sequence of choices, or each as an argument of its own.
        let choices: Vec<Obj<'_>> = match choices.len() {
            1 => {
                let one = choices.get_item(0)?;
                check_len(&one)?;
                one.try_iter()?.collect::<PyResult<_>>()?
            }
            _ => choices.iter().collect(),
        };
        if choices.len() > 64 {
            return Err(PyValueError::new_err(
                "Need at least 0 and at most 64 array objects.",
            ));
        }
        let choices = common_arrays(slf.py(), &choices)?;
        let mode = index_mode(mode)?;
        let r = guard(slf.py(), "choose", || {
            numers::manip::choose(&a, &choices, mode)
        })?;
        done_into(slf, r, out)
    }

    /// The slices along an axis where the condition is true.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.compress.html
    #[pyo3(signature = (condition, axis=None, out=None))]
    fn compress(
        slf: &Bound<'_, Self>,
        condition: &Obj<'_>,
        #[pyo3(from_py_with = c_axis)] axis: Option<isize>,
        out: Option<Bound<'_, PyArray>>,
    ) -> PyResult<Py<PyAny>> {
        let (a, cond) = (inner(slf), to_array(condition, None)?.0);
        let to = match (warn_of_kind(&a, &out)?, &out) {
            (true, Some(o)) => {
                Some(o.borrow().inner.dtype()).filter(|d| d.is_numeric() && a.dtype().is_numeric())
            }
            _ => None,
        };
        let r = guard_sized(slf.py(), "compress", a.len(), || {
            let r = numers::manip::compress(&cond, &a, axis)?;
            match to {
                Some(to) => r.astype(to),
                None => Ok(r),
            }
        })?;
        done_into(slf, r, out)
    }

    /// The values of `dtype` at byte `offset` of every element, a view where it can be.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.getfield.html
    #[pyo3(signature = (dtype, offset=0))]
    fn getfield(slf: &Bound<'_, Self>, dtype: &Obj<'_>, offset: isize) -> PyResult<Py<PyAny>> {
        let (a, dtype) = (inner(slf), to_dtype(dtype)?);
        let r = guard(slf.py(), "getfield", || {
            numers::structured::getfield(&a, dtype, offset)
        })?;
        view(slf, r)
    }

    /// Writes `val` as `dtype` at byte `offset` of every element.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.setfield.html
    #[pyo3(signature = (val, /, dtype, offset=0))]
    fn setfield(
        slf: &Bound<'_, Self>,
        val: &Obj<'_>,
        dtype: &Obj<'_>,
        offset: isize,
    ) -> PyResult<()> {
        let (py, a, dtype) = (slf.py(), inner(slf), to_dtype(dtype)?);
        // At its own shape: the core broadcasts it.
        let key = [numers::index::IndexItem::Ellipsis];
        let values = crate::convert::assigned(py, &a, &key, val, dtype)?;
        guard(py, "setfield", || {
            numers::structured::setfield(shared_mut(&a), &values, dtype, offset)
        })
    }

    /// The array with the bytes of every number reversed; `inplace` changes the array itself.
    #[pyo3(signature = (inplace=false))]
    fn byteswap(slf: &Bound<'_, Self>, inplace: bool) -> PyResult<Py<PyAny>> {
        let (py, a) = (slf.py(), inner(slf));
        if !inplace {
            let r = guard_sized(py, "byteswap", a.len(), || numers::manip::byteswap(&a))?;
            return kept(slf, Py::new(py, PyArray::new(r))?.into_any());
        }
        if !a.is_writeable() {
            return Err(PyValueError::new_err(
                "array to be byte-swapped is read-only",
            ));
        }
        guard(py, "byteswap", || {
            numers::manip::byteswap_in_place(shared_mut(&a))
        })?;
        Ok(slf.clone().into_any().unbind())
    }

    /// Always `'cpu'` (array API).
    #[getter]
    fn device(&self) -> &'static str {
        "cpu"
    }

    /// The array itself: `'cpu'` is the only device (array API).
    #[pyo3(signature = (device, /, *, stream=None))]
    fn to_device<'py>(
        slf: &Bound<'py, Self>,
        device: &str,
        stream: Option<&Obj<'py>>,
    ) -> PyResult<Bound<'py, Self>> {
        if stream.is_some_and(|s| !s.is_none()) {
            return Err(PyValueError::new_err(
                "The stream argument in to_device() is not supported",
            ));
        }
        if device != "cpu" {
            return Err(PyValueError::new_err(format!(
                "Unsupported device: {device}. Only 'cpu' is accepted."
            )));
        }
        Ok(slf.clone())
    }

    /// The indices of the elements that are not zero, one array per axis.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.nonzero.html
    fn nonzero<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let a = values(slf)?;
        let parts = guard_sized(slf.py(), "nonzero", a.len(), || a.nonzero())?;
        let items = parts
            .into_iter()
            .map(|p| Py::new(slf.py(), PyArray::new(p)))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(slf.py(), items)
    }
}

#[pymethods]
impl PyArray {
    /// Sets the WRITEABLE, ALIGNED or WRITEBACKIFCOPY flags.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.setflags.html
    #[pyo3(signature = (write=None, align=None, uic=None))]
    fn setflags(
        slf: &Bound<'_, Self>,
        write: Option<bool>,
        align: Option<bool>,
        uic: Option<bool>,
    ) -> PyResult<()> {
        if uic == Some(true) {
            return Err(PyValueError::new_err(
                "cannot set WRITEBACKIFCOPY flag to True",
            ));
        }
        if align == Some(false) {
            return Err(PyValueError::new_err("numers arrays are always aligned"));
        }
        match write {
            Some(w) => slf.borrow_mut().set_writeable(slf.py(), w),
            None => Ok(()),
        }
    }

    fn __imatmul__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        if crate::ufunc::overridden_inplace("matmul", slf.as_any(), other)? {
            return Ok(());
        }
        let r = crate::array::_matmul(slf.as_any(), other)?;
        let r = r.bind(slf.py());
        let r = to_array(r, None)?.0;
        let a = inner(slf);
        guard(slf.py(), "matmul", || {
            numers::reporting_casts("matmul", || numers::ufunc::assign(shared_mut(&a), &r))
        })
    }

    #[setter(real)]
    fn set_real(slf: &Bound<'_, Self>, value: &Obj<'_>) -> PyResult<()> {
        let a = inner(slf);
        let v = guard_view(slf.py(), "real", || numers::complex::real(&a))?;
        crate::convert::set(slf.py(), &v, &[numers::index::IndexItem::Ellipsis], value)
    }

    #[setter(imag)]
    fn set_imag(slf: &Bound<'_, Self>, value: &Obj<'_>) -> PyResult<()> {
        let a = inner(slf);
        if !a.dtype().native().is_complex() {
            return Err(PyTypeError::new_err(
                "array does not have imaginary part to set",
            ));
        }
        let v = guard_view(slf.py(), "imag", || numers::complex::imag(&a))?;
        crate::convert::set(slf.py(), &v, &[numers::index::IndexItem::Ellipsis], value)
    }

    /// Writes the elements to `fid` (a path or a file object): raw bytes, or text if `sep`.
    #[pyo3(signature = (fid, sep="", format="%s"))]
    fn tofile(slf: &Bound<'_, Self>, fid: &Obj<'_>, sep: &str, format: &str) -> PyResult<()> {
        let py = slf.py();
        let a = inner(slf);
        if !sep.is_empty() {
            // NumPy writes an ASCII format only.
            PyString::new(py, format).call_method1("encode", ("ascii",))?;
        }
        if fid.hasattr("write")? {
            // As NumPy, which writes to the file's descriptor: `io.BytesIO` has none.
            if fid.hasattr("fileno")? {
                fid.call_method0("fileno")?;
            }
            let mut buf = Vec::new();
            guard(py, "tofile", || {
                numers::io_binary::tofile(&mut buf, &a, sep, format)
            })?;
            let text = py.import("io")?.getattr("TextIOBase")?;
            if !sep.is_empty() && fid.is_instance(&text)? {
                fid.call_method1("write", (String::from_utf8_lossy(&buf),))?;
            } else {
                fid.call_method1("write", (pyo3::types::PyBytes::new(py, &buf),))?;
            }
            return Ok(());
        }
        let path: std::path::PathBuf = fid.extract()?;
        let file = std::fs::File::create(&path)?;
        guard(py, "tofile", || {
            numers::io_binary::tofile(std::io::BufWriter::new(file), &a, sep, format)
        })
    }
}

#[pymethods]
impl PyArray {
    /// The array API namespace: the `numers` module.
    #[pyo3(signature = (*, api_version=None))]
    fn __array_namespace__<'py>(
        slf: &Bound<'py, Self>,
        api_version: Option<&str>,
    ) -> PyResult<Bound<'py, PyAny>> {
        const VERSIONS: [&str; 5] = ["2021.12", "2022.12", "2023.12", "2024.12", "2025.12"];
        if let Some(v) = api_version.filter(|v| !VERSIONS.contains(v)) {
            return Err(PyValueError::new_err(format!(
                "Version \"{v}\" of the Array API Standard is not supported."
            )));
        }
        Ok(slf.py().import("numers")?.into_any())
    }
}
