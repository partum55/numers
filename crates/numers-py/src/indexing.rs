//! Set routines, searching and indexing helpers: `unique`, `isin`, `intersect1d`, `lexsort`,
//! `argwhere`, `take_along_axis`, `ravel_multi_index`, `ix_`, `fill_diagonal`, `pad`, `copyto`, bits.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyString, PyTuple};

use numers::manip::PadOptions;
use numers::sort::UniqueOptions;
use numers::{Array, BitOrder, Casting, DType, IndexMode, PadMode, manip, math_fn};

use crate::array::{PyArray, result};
use crate::convert::{check_len, sized, to_array, to_array_kept};
use crate::error::{cast_error, check_imaginary, guard, guard_casts, guard_sized};
use crate::ffi::shared_mut;
use crate::methods::{common_arrays, index_mode};
use crate::scalar::{coerce, is_number};

type Obj<'py> = Bound<'py, PyAny>;

fn arr(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(o, None)?.0)
}

/// `o` as an array in the byte order it has, for what keeps it.
fn kept(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array_kept(o, None)?.0)
}

fn arrays(seq: &Obj<'_>) -> PyResult<Vec<Array>> {
    check_len(seq)?;
    seq.try_iter()?.map(|x| arr(&x?)).collect()
}

fn new(py: Python<'_>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyArray::new(a))?.into_any())
}

fn tuple(py: Python<'_>, parts: Vec<Array>) -> PyResult<Py<PyAny>> {
    let items = parts
        .into_iter()
        .map(|p| new(py, p))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, items)?.into_any().unbind())
}

fn target(a: &Bound<'_, PyArray>) -> Array {
    a.borrow().inner.clone()
}

/// `unique` with the requested extras; `(values, index, inverse, counts)` with `None` gaps.
#[pyfunction]
#[pyo3(signature = (ar, index, inverse, counts, equal_nan=true, axis=None, sorted=true))]
#[allow(clippy::too_many_arguments)]
pub fn _unique(
    py: Python<'_>,
    ar: &Obj<'_>,
    index: bool,
    inverse: bool,
    counts: bool,
    equal_nan: bool,
    axis: Option<isize>,
    sorted: bool,
) -> PyResult<Py<PyAny>> {
    let a = kept(ar)?;
    if !sorted && !(index || inverse || counts) && axis.is_none() {
        let values = guard(py, "unique", || {
            numers::sort::unique_unsorted(&a, equal_nan)
        })?;
        let none = || py.None();
        return Ok((new(py, values)?, none(), none(), none())
            .into_pyobject(py)?
            .into_any()
            .unbind());
    }
    let opts = UniqueOptions {
        index,
        inverse,
        counts,
        equal_nan,
        axis,
    };
    let r = guard(py, "unique", || numers::sort::unique_with(&a, opts))?;
    let opt = |x: Option<Array>| -> PyResult<Py<PyAny>> {
        match x {
            Some(x) => new(py, x),
            None => Ok(py.None()),
        }
    };
    Ok(PyTuple::new(
        py,
        [
            new(py, r.values)?,
            opt(r.indices)?,
            opt(r.inverse)?,
            opt(r.counts)?,
        ],
    )?
    .into_any()
    .unbind())
}

/// The indirect stable sort by several keys, the last key first.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.lexsort.html
#[pyfunction]
#[pyo3(signature = (keys, axis=-1))]
pub fn lexsort(py: Python<'_>, keys: &Obj<'_>, axis: isize) -> PyResult<Py<PyAny>> {
    let k = arrays(keys)?;
    result(
        py,
        guard(py, "lexsort", || math_fn::lexsort(&k, axis))?,
        None,
    )
}

/// Whether each element is in the test elements.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.isin.html
#[pyfunction]
#[pyo3(signature = (element, test_elements, assume_unique=false, invert=false, *, kind=None))]
pub fn isin(
    py: Python<'_>,
    element: &Obj<'_>,
    test_elements: &Obj<'_>,
    assume_unique: bool,
    invert: bool,
    kind: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let (e, t) = (arr(element)?, arr(test_elements)?);
    let table = match kind {
        None | Some("sort") => false,
        Some("table") => true,
        Some(k) => {
            return Err(PyValueError::new_err(format!(
                "Invalid kind: '{k}'. Please use None, 'sort' or 'table'."
            )));
        }
    };
    result(
        py,
        guard(py, "isin", || {
            math_fn::isin(&e, &t, assume_unique, invert, table)
        })?,
        None,
    )
}

/// The sorted unique values that are in both arrays.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.intersect1d.html
#[pyfunction]
#[pyo3(signature = (ar1, ar2, assume_unique=false, return_indices=false))]
pub fn intersect1d(
    py: Python<'_>,
    ar1: &Obj<'_>,
    ar2: &Obj<'_>,
    assume_unique: bool,
    return_indices: bool,
) -> PyResult<Py<PyAny>> {
    let (a, b) = (arr(ar1)?, arr(ar2)?);
    let (v, idx) = guard(py, "intersect1d", || {
        math_fn::intersect1d(&a, &b, assume_unique, return_indices)
    })?;
    match idx {
        Some((i, j)) => tuple(py, vec![v, i, j]),
        None => new(py, v),
    }
}

/// `union1d`, `setdiff1d`, `setxor1d`.
#[pyfunction]
pub fn _setop(
    py: Python<'_>,
    kind: &str,
    ar1: &Obj<'_>,
    ar2: &Obj<'_>,
    assume_unique: bool,
) -> PyResult<Py<PyAny>> {
    let first = if kind == "setdiff1d" { kept } else { arr };
    let (a, b) = (first(ar1)?, arr(ar2)?);
    let r = guard(py, kind, || match kind {
        "union1d" => math_fn::union1d(&a, &b),
        "setdiff1d" => math_fn::setdiff1d(&a, &b, assume_unique),
        _ => math_fn::setxor1d(&a, &b, assume_unique),
    })?;
    new(py, r)
}

/// The indices of the non-zero elements, one row per element.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.argwhere.html
#[pyfunction]
pub fn argwhere(py: Python<'_>, a: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    new(py, guard(py, "argwhere", || manip::argwhere(&x))?)
}

/// How many elements of `a` are non-zero.
#[pyfunction]
pub fn _count_nonzero(py: Python<'_>, a: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let x = arr(a)?;
    let n = guard(py, "count_nonzero", || x.count_nonzero())?;
    crate::scalar::to_py(py, numers::Scalar::I64(n as i64))
}

/// Counts of each value in `x`, or sums of `weights`.
#[pyfunction]
pub fn _bincount(
    py: Python<'_>,
    x: &Obj<'_>,
    weights: Option<&Obj<'_>>,
    minlength: &Obj<'_>,
) -> PyResult<Py<PyAny>> {
    if minlength.is_none() {
        return Err(PyTypeError::new_err("use 0 instead of None for minlength"));
    }
    let minlength = usize::try_from(minlength.extract::<isize>()?)
        .map_err(|_| PyValueError::new_err("'minlength' must not be negative"))?;
    let mut a = arr(x)?;
    if a.is_empty() && !x.is_instance_of::<PyArray>() {
        a = guard(py, "bincount", || a.astype(numers::INTP))?; // `[]` is no float array here
    }
    let w = weights
        .filter(|w| !w.is_none())
        .map(|w| to_array(w, Some(numers::DType::F64)).map(|w| w.0))
        .transpose()?;
    for v in [Some(&a), w.as_ref()].into_iter().flatten() {
        match v.ndim() {
            0 => {
                return Err(PyValueError::new_err(
                    "object of too small depth for desired array",
                ));
            }
            1 => {}
            _ => {
                return Err(PyValueError::new_err("object too deep for desired array"));
            }
        }
    }
    if !(a.dtype().is_integer() || a.dtype().is_bool()) {
        return Err(cast_error(a.dtype(), numers::INTP, "safe"));
    }
    if let Some(w) = &w {
        if w.dtype().is_complex() || w.dtype() == DType::F128 {
            return Err(cast_error(w.dtype(), numers::DType::F64, "safe"));
        }
        if w.len() != a.len() {
            return Err(PyValueError::new_err(
                "The weights and list don't have the same length.",
            ));
        }
    }
    let r = guard(py, "bincount", || {
        numers::index::bincount(&a, w.as_ref(), minlength)
    })?;
    new(py, r)
}

#[pyfunction]
pub fn extract(py: Python<'_>, condition: &Obj<'_>, arr_: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let (c, a) = (arr(condition)?, kept(arr_)?);
    new(py, guard(py, "extract", || manip::extract(&c, &a))?)
}

#[pyfunction]
pub fn place(
    py: Python<'_>,
    arr_: &Bound<'_, PyArray>,
    mask: &Obj<'_>,
    vals: &Obj<'_>,
) -> PyResult<()> {
    let a = target(arr_);
    let (m, v) = (arr(mask)?, to_array(vals, Some(a.dtype()))?.0);
    guard(py, "place", || manip::place(shared_mut(&a), &m, &v))
}

#[pyfunction]
pub fn putmask(
    py: Python<'_>,
    a: &Bound<'_, PyArray>,
    mask: &Obj<'_>,
    values: &Obj<'_>,
) -> PyResult<()> {
    let x = target(a);
    if !x.dtype().is_text() && to_array(values, None)?.0.dtype().is_text() {
        return Err(PyTypeError::new_err(format!(
            "Cannot cast array data from str/bytes to dtype({}) according to the rule 'safe'",
            x.dtype().repr_text()
        )));
    }
    let (m, v) = (arr(mask)?, to_array(values, Some(x.dtype()))?.0);
    // Raw bytes read as truth values, but NumPy takes no mask of them.
    if m.dtype().kind_char() == 'V' {
        return Err(PyTypeError::new_err(format!(
            "Cannot cast array data from dtype({}) to dtype('bool') according to the rule 'safe'",
            m.dtype().repr_text()
        )));
    }
    guard(py, "putmask", || manip::putmask(shared_mut(&x), &m, &v))
}

/// Elements chosen from a list of arrays by a list of conditions.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.select.html
#[pyfunction]
#[pyo3(signature = (condlist, choicelist, default=None))]
pub fn select(
    py: Python<'_>,
    condlist: &Obj<'_>,
    choicelist: &Obj<'_>,
    default: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let c = arrays(condlist)?;
    // The default takes part in the common dtype like one more choice.
    check_len(choicelist)?;
    let mut ch: Vec<Obj<'_>> = choicelist.try_iter()?.collect::<PyResult<_>>()?;
    ch.push(match default {
        Some(d) => d.clone(),
        None => 0i64.into_pyobject(py)?.into_any(),
    });
    let mut ch = common_arrays(py, &ch)?;
    let d = ch.pop().expect("the default");
    new(py, guard(py, "select", || manip::select_with(&c, &ch, &d))?)
}

#[pyfunction]
#[pyo3(signature = (arr_, indices, axis=-1))]
pub fn take_along_axis(
    py: Python<'_>,
    arr_: &Obj<'_>,
    indices: &Obj<'_>,
    axis: Option<isize>,
) -> PyResult<Py<PyAny>> {
    let (a, i) = (kept(arr_)?, arr(indices)?);
    new(
        py,
        guard(py, "take_along_axis", || {
            manip::take_along_axis(&a, &i, axis)
        })?,
    )
}

#[pyfunction]
pub fn put_along_axis(
    py: Python<'_>,
    arr_: &Bound<'_, PyArray>,
    indices: &Obj<'_>,
    values: &Obj<'_>,
    axis: Option<isize>,
) -> PyResult<()> {
    let a = target(arr_);
    let (i, v) = (arr(indices)?, to_array(values, Some(a.dtype()))?.0);
    let Some(axis) = axis else {
        if i.ndim() != 1 {
            return Err(PyValueError::new_err(
                "when axis=None, `indices` must have a single dimension.",
            ));
        }
        return guard(py, "put_along_axis", || {
            let v = v.broadcast_to(i.shape())?;
            manip::put(shared_mut(&a), &i, &v, IndexMode::Raise)
        });
    };
    guard(py, "put_along_axis", || {
        manip::put_along_axis(shared_mut(&a), &i, &v, axis)
    })
}

/// One array of coordinates; the empty list, which would be a float array, gets NumPy's refusal.
fn coordinates(o: &Obj<'_>) -> PyResult<Array> {
    let a = arr(o)?;
    if a.is_empty() && a.dtype().is_float() && !o.is_instance_of::<PyArray>() {
        return Err(PyTypeError::new_err(
            "indices must be integral: the provided empty sequence was inferred as float. Wrap it \
             with 'np.array(indices, dtype=np.intp)'",
        ));
    }
    Ok(a)
}

/// The flat indices of tuples of coordinate arrays.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.ravel_multi_index.html
#[pyfunction]
#[pyo3(signature = (multi_index, dims, mode=None, order="C"))]
pub fn ravel_multi_index(
    py: Python<'_>,
    multi_index: &Obj<'_>,
    #[pyo3(from_py_with = sized)] dims: Vec<usize>,
    mode: Option<&Obj<'_>>,
    order: &str,
) -> PyResult<Py<PyAny>> {
    check_len(multi_index)?;
    let parts = multi_index.try_iter()?;
    let m = parts
        .map(|x| coordinates(&x?))
        .collect::<PyResult<Vec<_>>>()?;
    let modes = match mode {
        None => vec![IndexMode::Raise],
        Some(m) if m.is_instance_of::<PyString>() => vec![index_mode(&m.extract::<String>()?)?],
        Some(all) => {
            let names: Vec<String> = sized(all)?;
            names
                .iter()
                .map(|m| index_mode(m))
                .collect::<PyResult<_>>()?
        }
    };
    let work = m.iter().map(Array::len).max().unwrap_or(0);
    let r = guard_sized(py, "ravel_multi_index", work, || {
        manip::ravel_multi_index_with(&m, &dims, &modes, order == "F")
    })?;
    result(py, r, None)
}

/// The coordinate arrays of flat indices.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.unravel_index.html
#[pyfunction]
#[pyo3(signature = (indices, shape, order="C"))]
pub fn unravel_index(
    py: Python<'_>,
    indices: &Obj<'_>,
    shape: &Obj<'_>,
    order: &str,
) -> PyResult<Py<PyAny>> {
    let i = coordinates(indices)?;
    let dims: Vec<usize> = shape
        .extract::<usize>()
        .map(|n| vec![n])
        .or_else(|_| sized(shape))?;
    let parts = guard_sized(py, "unravel_index", i.len(), || {
        manip::unravel_index(&i, &dims, order == "F")
    })?;
    let items = parts
        .into_iter()
        .map(|p| result(py, p, None))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, items)?.into_any().unbind())
}

/// An open mesh of index arrays from several sequences.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.ix_.html
#[pyfunction]
#[pyo3(name = "ix_", signature = (*args))]
pub fn ix(py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
    let index = |x: Obj<'_>| {
        let a = kept(&x)?;
        match a.is_empty() && !x.is_instance_of::<PyArray>() {
            true => guard(py, "ix_", || a.astype(numers::INTP)), // `[]` is no float array here
            false => Ok(a),
        }
    };
    let a = args.iter().map(index).collect::<PyResult<Vec<_>>>()?;
    tuple(py, guard(py, "ix_", || manip::ix(&a))?)
}

/// Fills the main diagonal of an array in place.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.fill_diagonal.html
#[pyfunction]
#[pyo3(signature = (a, val, wrap=false))]
pub fn fill_diagonal(
    py: Python<'_>,
    a: &Bound<'_, PyArray>,
    val: &Obj<'_>,
    wrap: bool,
) -> PyResult<()> {
    let x = target(a);
    if x.dtype().is_numeric() && is_number(val)? {
        let s = coerce(val, x.dtype())?;
        return guard(py, "fill_diagonal", || {
            manip::fill_diagonal_scalar(shared_mut(&x), s, wrap)
        });
    }
    let v = to_array(val, Some(x.dtype()))?.0;
    guard(py, "fill_diagonal", || {
        manip::fill_diagonal(shared_mut(&x), &v, wrap)
    })
}

/// Copies values from one array into another, with broadcasting.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.copyto.html
#[pyfunction]
#[pyo3(signature = (dst, src, casting="same_kind", r#where=None))]
pub fn copyto(
    py: Python<'_>,
    dst: &Bound<'_, PyArray>,
    src: &Obj<'_>,
    casting: &str,
    r#where: Option<&Obj<'_>>,
) -> PyResult<()> {
    let d = target(dst);
    let rule = Casting::parse(casting).map_err(|_| {
        PyValueError::new_err(format!(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe' (got '{casting}')"
        ))
    })?;
    let w = match r#where.filter(|w| !w.is_none()) {
        Some(w) => Some(to_array(w, Some(numers::DType::Bool))?.0),
        None => None,
    };
    // A Python number takes the dtype it is copied to, as in a ufunc.
    let weak = src.is_exact_instance_of::<PyFloat>() || src.is_exact_instance_of::<PyInt>();
    let own = match src.is_exact_instance_of::<PyInt>() {
        true => DType::I64,
        false => DType::F64,
    };
    let to = d.dtype();
    if matches!(to, DType::Datetime(u) if u.is_generic()) && src.is_instance_of::<PyInt>() {
        return Err(PyValueError::new_err(
            "Converting an integer to a NumPy datetime requires a specified unit",
        ));
    }
    let fits = to.is_float() || to.is_complex() || to.is_integer() && own == DType::I64;
    let s = match to {
        // An equivalent dtype is asked for, and a Python number has its default one.
        _ if weak && fits && to != own && matches!(rule, Casting::No | Casting::Equiv) => {
            return Err(crate::error::cast_error(own, to, casting));
        }
        _ if weak && fits => {
            let v = crate::scalar::coerce(src, d.dtype())?;
            guard(py, "copyto", || numers::Array::from_scalar(v))?
        }
        _ => arr(src)?,
    };
    if numers::can_cast(s.dtype(), d.dtype(), rule) {
        check_imaginary(py, s.dtype(), d.dtype())?;
    }
    guard_casts(py, "copyto", d.len(), || {
        manip::copyto(shared_mut(&d), &s, rule, w.as_ref())
    })
}

fn bit_order(o: &str) -> PyResult<BitOrder> {
    match o {
        "big" => Ok(BitOrder::Big),
        "little" => Ok(BitOrder::Little),
        _ => Err(PyValueError::new_err(
            "'order' must be either 'little' or 'big'",
        )),
    }
}

/// The elements of a binary array packed into the bits of uint8.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.packbits.html
#[pyfunction]
#[pyo3(signature = (a, axis=None, bitorder="big"))]
pub fn packbits(
    py: Python<'_>,
    a: &Obj<'_>,
    axis: Option<isize>,
    bitorder: &str,
) -> PyResult<Py<PyAny>> {
    let (x, o) = (arr(a)?, bit_order(bitorder)?);
    new(py, guard(py, "packbits", || manip::packbits(&x, axis, o))?)
}

/// The bits of a uint8 array unpacked into a binary array.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.unpackbits.html
#[pyfunction]
#[pyo3(signature = (a, axis=None, count=None, bitorder="big"))]
pub fn unpackbits(
    py: Python<'_>,
    a: &Obj<'_>,
    axis: Option<isize>,
    count: Option<isize>,
    bitorder: &str,
) -> PyResult<Py<PyAny>> {
    let (x, o) = (arr(a)?, bit_order(bitorder)?);
    new(
        py,
        guard(py, "unpackbits", || manip::unpackbits(&x, axis, count, o))?,
    )
}

/// `pad` with one `(before, after)` pair per axis in `pad_width`, `values` (`constant_values` or
/// `end_values`) and `stat_length`.
#[pyfunction]
#[pyo3(signature = (array, pad_width, mode, values=None, stat_length=None, odd=false))]
pub fn _pad(
    py: Python<'_>,
    array: &Obj<'_>,
    #[pyo3(from_py_with = sized)] pad_width: Vec<(usize, usize)>,
    mode: &str,
    values: Option<&Obj<'_>>,
    stat_length: Option<Vec<(Option<usize>, Option<usize>)>>,
    odd: bool,
) -> PyResult<Py<PyAny>> {
    let a = kept(array)?;
    let mode = match mode {
        "constant" => PadMode::Constant,
        "edge" => PadMode::Edge,
        "reflect" => PadMode::Reflect,
        "symmetric" => PadMode::Symmetric,
        "wrap" => PadMode::Wrap,
        "maximum" => PadMode::Maximum,
        "mean" => PadMode::Mean,
        "median" => PadMode::Median,
        "minimum" => PadMode::Minimum,
        "linear_ramp" => PadMode::LinearRamp,
        "empty" => PadMode::Empty,
        m => {
            return Err(PyValueError::new_err(format!(
                "mode '{m}' is not supported"
            )));
        }
    };
    let mut flat = Vec::new();
    if let Some(v) = values {
        let v = arr(v)?;
        guard(py, "pad", || v.for_each_scalar(|_, s| flat.push(s)))?;
    }
    let values: Vec<_> = flat.as_chunks().0.iter().map(|&[b, e]| (b, e)).collect();
    let stat_length = stat_length.unwrap_or_default();
    let opts = PadOptions {
        values: &values,
        stat_length: &stat_length,
        odd,
    };
    new(
        py,
        guard(py, "pad", || manip::pad_with(&a, &pad_width, mode, opts))?,
    )
}
