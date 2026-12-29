//! `numers.ma`: the masked arrays of `numers::ma`. A masked array crosses as its data (an
//! `Array`) and its mask (an `Array` of `bool`, or `None` for `nomask`); `numers.ma` keeps them.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyOverflowError, PyRuntimeWarning, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

use numers::ma::{self, MaskedArray, Operand as MaskedOperand, RecordFill};
use numers::reduce::{NanOp, ReduceOptions, Reduction};
use numers::shape::JoinMode;
use numers::ufunc::Ufunc;
use numers::{Array, DType, Element, Scalar};

use crate::array::{PyArray, axes_of, result};
use crate::convert::{check_len, index_key, sized, to_array, to_array_kept};
use crate::dtype::{PyDType, to_dtype};
use crate::error::guard;
use crate::ffi::shared_mut;
use crate::math::conv_mode;
use crate::methods::{dtype_opt, index_array, index_mode};
use crate::scalar::{Operand, element_builtin, element_of, element_to_py, is_scalar};

type Obj<'py> = Bound<'py, PyAny>;
/// Data and mask, as they go back to Python.
type Pair = (Py<PyAny>, Py<PyAny>);

fn array(obj: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(obj, None)?.0)
}

/// The data itself, in the byte order it has: for what writes into it or gives it back.
fn kept(obj: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array_kept(obj, None)?.0)
}

/// [`masked`] on the data itself (see [`kept`]).
fn masked_kept(data: &Obj<'_>, m: Option<&Obj<'_>>) -> PyResult<MaskedArray> {
    let py = data.py();
    let (d, m) = (kept(data)?, mask(m)?);
    guard(py, "masked_array", || MaskedArray::new(d, m))
}

/// An optional array argument: a mask, a fill value.
fn mask(obj: Option<&Obj<'_>>) -> PyResult<Option<Array>> {
    match obj {
        Some(m) if !m.is_none() => Ok(Some(array(m)?)),
        _ => Ok(None),
    }
}

fn masked(data: &Obj<'_>, m: Option<&Obj<'_>>) -> PyResult<MaskedArray> {
    let py = data.py();
    let (d, m) = (array(data)?, mask(m)?);
    guard(py, "masked_array", || MaskedArray::new(d, m))
}

fn new(py: Python<'_>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyArray::new(a))?.into_any())
}

fn pair(py: Python<'_>, m: MaskedArray) -> PyResult<Pair> {
    let mask = match m.mask {
        Some(m) => new(py, m)?,
        None => py.None(),
    };
    Ok((new(py, m.data)?, mask))
}

fn runs_of(v: Vec<(usize, usize)>, py: Python<'_>) -> PyResult<Py<PyAny>> {
    let slices = v
        .into_iter()
        .map(|(a, b)| pyo3::types::PySlice::new(py, a as isize, b as isize, 1))
        .map(|s| {
            // NumPy's have no step.
            let (a, b) = (s.getattr("start")?, s.getattr("stop")?);
            py.import("builtins")?.getattr("slice")?.call1((a, b))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, slices)?.into_any().unbind())
}

fn ufunc_of(name: &str) -> PyResult<Ufunc> {
    Ufunc::ALL
        .iter()
        .copied()
        .find(|u| u.name().to_str() == Ok(name))
        .ok_or_else(|| PyValueError::new_err(format!("no ufunc {name}")))
}

/// `numpy.ma.masked_array(data, mask)`: the mask cast and fitted to the data.
#[pyfunction]
#[pyo3(signature = (data, mask=None))]
pub fn _ma_new(py: Python<'_>, data: &Obj<'_>, mask: Option<&Obj<'_>>) -> PyResult<Pair> {
    pair(py, masked_kept(data, mask)?)
}

/// The dtype of the mask of an array of `dtype`: `bool` for every element of every field.
#[pyfunction]
pub fn _ma_mask_dtype(py: Python<'_>, dtype: &Obj<'_>) -> PyResult<PyDType> {
    let d = to_dtype(dtype)?;
    Ok(guard(py, "make_mask_descr", || ma::mask_dtype(d))?.into())
}

/// Which records are masked in every field.
#[pyfunction]
pub fn _ma_record_mask(py: Python<'_>, mask: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let m = array(mask)?;
    new(py, guard(py, "recordmask", || ma::record_mask(&m))?)
}

/// `a == b` and the other comparisons of masked records.
#[pyfunction]
pub fn _ma_compare_records(
    py: Python<'_>,
    name: &str,
    a: (Obj<'_>, Obj<'_>),
    b: (Obj<'_>, Obj<'_>),
) -> PyResult<Pair> {
    let op = ufunc_of(name)?;
    let (x, y) = (masked(&a.0, Some(&a.1))?, masked(&b.0, Some(&b.1))?);
    pair(
        py,
        guard(py, name, || {
            MaskedArray::compare(op, x.operand(), y.operand())
        })?,
    )
}

/// A comparison of masked arrays, given `check`, that of their data.
#[pyfunction]
pub fn _ma_compared(
    py: Python<'_>,
    name: &str,
    check: &Obj<'_>,
    a: Option<&Obj<'_>>,
    b: Option<&Obj<'_>>,
) -> PyResult<Pair> {
    let op = ufunc_of(name)?;
    let (check, a, b) = (array(check)?, mask(a)?, mask(b)?);
    pair(
        py,
        guard(py, name, || {
            MaskedArray::compared(op, check, a.as_ref(), b.as_ref())
        })?,
    )
}

/// The masked ufunc `name` of `(data, mask)` operands; data may be Python numbers.
#[pyfunction]
#[pyo3(signature = (name, *ops))]
pub fn _ma_ufunc(py: Python<'_>, name: &str, ops: &Bound<'_, PyTuple>) -> PyResult<Pair> {
    let op = ufunc_of(name)?;
    if ops.len() != op.inputs() {
        return Err(PyTypeError::new_err(format!(
            "{name} takes {} operands",
            op.inputs()
        )));
    }
    let mut data = Vec::new();
    let mut masks = Vec::new();
    for o in ops.iter() {
        let (d, m): (Obj<'_>, Obj<'_>) = o.extract()?;
        let d = Operand::of(&d)?
            .ok_or_else(|| PyTypeError::new_err(format!("{name}: unsupported operand")))?;
        data.push(d);
        masks.push(mask(Some(&m))?);
    }
    let operand = |i: usize| MaskedOperand {
        data: data[i].input(None),
        mask: masks[i].as_ref(),
    };
    let r = guard(py, name, || match op.inputs() {
        1 => MaskedArray::unary(op, operand(0)),
        _ => MaskedArray::binary(op, operand(0), operand(1)),
    })?;
    pair(py, r)
}

/// The mask of a `numers` ufunc called on masked arrays, of the operands `ops` with `masks`;
/// writes what NumPy puts in `result` where they are out of the domain of the ufunc.
#[pyfunction]
pub fn _ma_wrap_ufunc(
    py: Python<'_>,
    name: &str,
    result: Option<&Obj<'_>>,
    ops: &Bound<'_, PyTuple>,
    masks: Vec<Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let op = Ufunc::ALL
        .iter()
        .copied()
        .find(|u| u.name().to_str() == Ok(name) && u.inputs() == ops.len());
    let result = result.map(kept).transpose()?;
    let masks = masks.iter().map(array).collect::<PyResult<Vec<_>>>()?;
    let ops = match op {
        Some(_) => ops
            .iter()
            .map(|o| Operand::of(&o))
            .collect::<PyResult<Option<Vec<_>>>>()?
            .ok_or_else(|| PyTypeError::new_err(format!("{name}: unsupported operand")))?,
        None => Vec::new(),
    };
    let inputs: Vec<_> = ops.iter().map(|o| o.input(None)).collect();
    let r = guard(py, name, || {
        ma::wrap_ufunc(op, result.as_ref().map(shared_mut), &inputs, &masks)
    })?;
    optional(py, r)
}

/// `data op= other` in place for a masked array; the mask afterwards (the same one if it had one).
#[pyfunction]
pub fn _ma_inplace(
    py: Python<'_>,
    name: &str,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    other: (Obj<'_>, Obj<'_>),
) -> PyResult<Py<PyAny>> {
    let op = ufunc_of(name)?;
    let mut x = masked_kept(data, mask)?;
    let d = Operand::of(&other.0)?
        .ok_or_else(|| PyTypeError::new_err(format!("{name}: unsupported operand")))?;
    let om = self::mask(Some(&other.1))?;
    let had = x.mask.is_some();
    guard(py, name, || {
        crate::ffi::masked_inplace(
            &mut x,
            op,
            MaskedOperand {
                data: d.input(None),
                mask: om.as_ref(),
            },
        )
    })?;
    match (x.mask, mask) {
        (Some(_), Some(old)) if had => Ok(old.clone().unbind()),
        (Some(m), _) => new(py, m),
        (None, _) => Ok(py.None()),
    }
}

/// A masked reduction: `sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `any`, `all`,
/// `argmin`, `argmax`.
#[pyfunction]
#[pyo3(signature = (kind, data, mask, axis=None, keepdims=false, ddof=0.0, dtype=None))]
#[allow(clippy::too_many_arguments)]
pub fn _ma_reduce(
    py: Python<'_>,
    kind: &str,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<&Obj<'_>>,
    keepdims: bool,
    ddof: f64,
    dtype: Option<&Obj<'_>>,
) -> PyResult<Pair> {
    use Reduction::*;
    let what = match kind {
        "sum" => Sum,
        "prod" => Prod,
        "min" => Min,
        "max" => Max,
        "mean" => Mean,
        "var" => Var,
        "std" => Std,
        "any" => Any,
        "all" => All,
        "argmin" => Argmin,
        "argmax" => Argmax,
        _ => return Err(PyValueError::new_err(format!("no masked reduction {kind}"))),
    };
    let x = masked(data, mask)?;
    let axes = axes_of(axis)?;
    let opts = ReduceOptions {
        keepdims,
        ddof,
        dtype: dtype_opt(dtype)?,
        ..Default::default()
    };
    let r = guard(py, kind, || x.reduce(what, axes.as_deref(), opts))?;
    pair(py, r)
}

/// How many elements are not masked along `axis`.
#[pyfunction]
#[pyo3(signature = (data, mask, axis=None, keepdims=false))]
pub fn _ma_count(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<&Obj<'_>>,
    keepdims: bool,
) -> PyResult<Py<PyAny>> {
    let x = masked(data, mask)?;
    let axes = axes_of(axis)?;
    let r = guard(py, "count", || x.count(axes.as_deref(), keepdims))?;
    result(py, r, None)
}

/// The data with masked elements replaced by `fill`, or the default fill value of the dtype.
#[pyfunction]
#[pyo3(signature = (data, mask, fill=None))]
pub fn _ma_filled(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    fill: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let x = masked_kept(data, mask)?;
    let fill = self::mask(fill)?;
    let r = guard(py, "filled", || match &fill {
        Some(f) => x.filled_with(f),
        None => x.filled(None),
    })?;
    new(py, r)
}

/// The unmasked elements, flat.
#[pyfunction]
pub fn _ma_compressed(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let x = masked(data, mask)?;
    new(py, guard(py, "compressed", || x.compressed())?)
}

/// `cumsum` or `cumprod` over the unmasked elements.
#[pyfunction]
pub fn _ma_cumulate(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<isize>,
    multiply: bool,
) -> PyResult<Pair> {
    let x = masked(data, mask)?;
    pair(py, guard(py, "cumsum", || x.cumulate(axis, multiply))?)
}

/// `a[key]` as `(data, mask, item)`: data and mask views where they can be, and whether the
/// result is one element.
#[pyfunction]
pub fn _ma_getitem(
    py: Python<'_>,
    data: &Bound<'_, PyArray>,
    mask: Option<&Obj<'_>>,
    key: &Obj<'_>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, bool)> {
    let x = masked_kept(data.as_any(), mask)?;
    let key = index_key(key)?;
    let (r, item) = guard(py, "getitem", || x.get(&key))?;
    let d = Py::new(py, PyArray::derived(data, r.data))?.into_any();
    let m = match r.mask {
        Some(m) => new(py, m)?,
        None => py.None(),
    };
    Ok((d, m, item))
}

/// `a[key] = value`, masking `a[key]` if `value` is `None`; the mask afterwards.
#[pyfunction]
#[pyo3(signature = (data, mask, key, value=None, value_mask=None, hard=false, masked_key=false))]
#[allow(clippy::too_many_arguments)]
pub fn _ma_setitem(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    key: &Obj<'_>,
    value: Option<&Obj<'_>>,
    value_mask: Option<&Obj<'_>>,
    hard: bool,
    masked_key: bool,
) -> PyResult<Py<PyAny>> {
    let mut x = masked_kept(data, mask)?;
    x.hard_mask = hard;
    let key = index_key(key)?;
    let v = match value {
        Some(v) => Some(masked(v, value_mask)?),
        None => None,
    };
    guard(py, "setitem", || {
        crate::ffi::masked_set(&mut x, &key, v.as_ref(), masked_key)
    })?;
    match (x.mask, mask) {
        (Some(m), Some(old)) if !old.is_none() && array(old)?.shares_storage(&m) => {
            Ok(old.clone().unbind())
        }
        (Some(m), _) => new(py, m),
        (None, _) => Ok(py.None()),
    }
}

fn sort_kind(kind: Option<&str>) -> numers::sort::SortKind {
    use numers::sort::SortKind::*;
    match kind.and_then(|k| k.bytes().next()) {
        Some(b'm') => Mergesort,
        Some(b'h') => Heapsort,
        Some(b's') => Stable,
        _ => Quicksort,
    }
}

/// The indices that sort the array, masked elements last (or first without `endwith`).
#[pyfunction]
#[pyo3(signature = (data, mask, axis=None, kind=None, endwith=true, fill=None, order=Vec::new()))]
#[allow(clippy::too_many_arguments)]
pub fn _ma_argsort(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<isize>,
    kind: Option<&str>,
    endwith: bool,
    fill: Option<&Obj<'_>>,
    #[pyo3(from_py_with = sized)] order: Vec<String>,
) -> PyResult<Py<PyAny>> {
    let x = masked(data, mask)?;
    let fill = self::mask(fill)?;
    let order: Vec<&str> = order.iter().map(String::as_str).collect();
    let r = guard(py, "argsort", || {
        x.argsort(axis, sort_kind(kind), endwith, fill.as_ref(), &order)
    })?;
    new(py, r)
}

/// A sorted copy, masked elements last (or first without `endwith`).
#[pyfunction]
#[pyo3(signature = (data, mask, axis=None, kind=None, endwith=true, fill=None, order=Vec::new()))]
#[allow(clippy::too_many_arguments)]
pub fn _ma_sort(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<isize>,
    kind: Option<&str>,
    endwith: bool,
    fill: Option<&Obj<'_>>,
    #[pyo3(from_py_with = sized)] order: Vec<String>,
) -> PyResult<Pair> {
    let x = masked(data, mask)?;
    let fill = self::mask(fill)?;
    let order: Vec<&str> = order.iter().map(String::as_str).collect();
    let r = guard(py, "sort", || {
        x.sort(axis, sort_kind(kind), endwith, fill.as_ref(), &order)
    })?;
    pair(py, r)
}

/// `(data, mask)` pairs joined: `mode` is `concatenate`, `stack`, `vstack`, `hstack`,
/// `dstack` or `column_stack`.
#[pyfunction]
#[pyo3(signature = (pairs, mode, axis=Some(0)))]
pub fn _ma_join(
    py: Python<'_>,
    #[pyo3(from_py_with = sized)] pairs: Vec<(Obj<'_>, Obj<'_>)>,
    mode: &str,
    axis: Option<isize>,
) -> PyResult<Pair> {
    let xs = pairs
        .iter()
        .map(|(d, m)| masked(d, Some(m)))
        .collect::<PyResult<Vec<_>>>()?;
    let mode = match mode {
        "concatenate" => JoinMode::Concatenate(axis),
        "stack" => JoinMode::Stack(axis.unwrap_or(0)),
        "vstack" => JoinMode::Vstack,
        "hstack" => JoinMode::Hstack,
        "dstack" => JoinMode::Dstack,
        "column_stack" => JoinMode::ColumnStack,
        _ => return Err(PyValueError::new_err(format!("no join {mode}"))),
    };
    let refs: Vec<&MaskedArray> = xs.iter().collect();
    pair(
        py,
        guard(py, "concatenate", || MaskedArray::join(&refs, mode))?,
    )
}

/// `numpy.ma.dot` of two `(data, mask)` pairs.
#[pyfunction]
pub fn _ma_dot(
    py: Python<'_>,
    a: (Obj<'_>, Obj<'_>),
    b: (Obj<'_>, Obj<'_>),
    strict: bool,
) -> PyResult<Pair> {
    let (x, y) = (masked(&a.0, Some(&a.1))?, masked(&b.0, Some(&b.1))?);
    crate::linalg::warn_interleaved(py, &x.data, &y.data)?;
    pair(py, guard(py, "dot", || MaskedArray::dot(&x, &y, strict))?)
}

/// The data with invalid and masked elements replaced by `fill`, all masked.
#[pyfunction]
#[pyo3(signature = (data, mask, fill=None))]
pub fn _ma_fix_invalid(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    fill: Option<&Obj<'_>>,
) -> PyResult<Pair> {
    let x = masked(data, mask)?;
    let fill = match fill {
        Some(f) if !f.is_none() => {
            let f = array(f)?;
            Some(guard(py, "fix_invalid", || f.element(&vec![0; f.ndim()]))?)
        }
        _ => None,
    };
    pair(
        py,
        guard(py, "fix_invalid", || x.fix_invalid(fill.as_ref()))?,
    )
}

/// The weighted average of the unmasked elements and the sum of their weights, given as
/// `(data, mask)`.
#[pyfunction]
#[pyo3(signature = (data, mask, axis=None, weights=None, keepdims=false))]
pub fn _ma_average(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<&Obj<'_>>,
    weights: Option<(Obj<'_>, Obj<'_>)>,
    keepdims: bool,
) -> PyResult<(Pair, Pair)> {
    let x = masked(data, mask)?;
    let axes = axes_of(axis)?;
    let w = weights.map(|(d, m)| masked(&d, Some(&m))).transpose()?;
    let (avg, wsum) = guard(py, "average", || {
        x.average(axes.as_deref(), w.as_ref(), keepdims)
    })?;
    Ok((pair(py, avg)?, pair(py, wsum)?))
}

/// The median of the unmasked elements.
#[pyfunction]
#[pyo3(signature = (data, mask, axis=None, keepdims=false))]
pub fn _ma_median(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<&Obj<'_>>,
    keepdims: bool,
) -> PyResult<Pair> {
    let x = masked(data, mask)?;
    let axes = axes_of(axis)?;
    pair(
        py,
        guard(py, "median", || x.median(axes.as_deref(), keepdims))?,
    )
}

/// The data without the indices along `axes` where any element is masked.
#[pyfunction]
#[pyo3(signature = (data, mask, axes=None))]
pub fn _ma_compress_nd(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axes: Option<&Obj<'_>>,
) -> PyResult<Py<PyAny>> {
    let x = masked(data, mask)?;
    let axes = axes_of(axes)?;
    new(
        py,
        guard(py, "compress_nd", || x.compress_nd(axes.as_deref()))?,
    )
}

/// Whole rows and/or columns masked where any element is.
#[pyfunction]
#[pyo3(signature = (data, mask, axis=None))]
pub fn _ma_mask_rowcols(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<isize>,
) -> PyResult<Pair> {
    let x = masked(data, mask)?;
    pair(py, guard(py, "mask_rowcols", || x.mask_rowcols(axis))?)
}

/// `masked_where`, `masked_invalid` (`cond` is `None`) and `masked_values` (`value` given).
#[pyfunction]
#[pyo3(signature = (data, mask, cond=None, value=None, rtol=1e-5, atol=1e-8))]
pub fn _ma_masked_where(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    cond: Option<&Obj<'_>>,
    value: Option<&Obj<'_>>,
    rtol: f64,
    atol: f64,
) -> PyResult<Pair> {
    let x = masked_kept(data, mask)?;
    if let Some(v) = value {
        let v = crate::scalar::infer(v)?
            .ok_or_else(|| PyTypeError::new_err("masked_values takes a number"))?;
        return pair(
            py,
            guard(py, "masked_values", || ma::masked_values(&x, v, rtol, atol))?,
        );
    }
    let r = match cond {
        Some(c) => {
            let c = array(c)?;
            guard(py, "masked_where", || ma::masked_where(&c, &x))?
        }
        None => guard(py, "masked_invalid", || ma::masked_invalid(&x))?,
    };
    pair(py, r)
}

/// `default_fill_value`, `maximum_fill_value` or `minimum_fill_value` of a dtype.
#[pyfunction]
pub fn _ma_fill_value(py: Python<'_>, kind: &str, dtype: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let d = to_dtype(dtype)?;
    let a = guard(py, "fill_value", || match kind {
        "max" => ma::extreme_fill_value(d, false),
        "min" => ma::extreme_fill_value(d, true),
        _ => ma::default_fill_value(d).and_then(|e| e.to_array(e.dtype())),
    })?;
    element_to_py(py, a, None)
}

/// A fill value of records from Python: a number or text for all fields, or a sequence.
fn record_fill(obj: &Obj<'_>) -> PyResult<RecordFill> {
    if let Some(e) = element_of(obj)? {
        return Ok(RecordFill::One(e));
    }
    check_len(obj)?;
    let items = obj.try_iter()?.map(|x| record_fill(&x?));
    Ok(RecordFill::Each(items.collect::<PyResult<_>>()?))
}

/// Whether the cast of a fill value to `to` loses it: a float that no integer of `to` holds.
fn loses(a: &Array, to: DType) -> bool {
    if !to.is_integer() || !(a.dtype().is_float() || a.dtype().is_complex()) || a.ndim() > 0 {
        return false;
    }
    let v = match a.get_scalar(&[]) {
        Ok(Scalar::C64(_) | Scalar::C128(_)) | Err(_) => return false,
        Ok(s) => s.to_f64().unwrap_or(f64::NAN).trunc(),
    };
    !to.iinfo()
        .is_ok_and(|i| v >= i.min as f64 && v <= i.max as f64 && (v as i128) <= i.max)
}

/// `value` as the fill value of an array of `dtype`, a 0-d array; the default one for `None`.
#[pyfunction]
pub fn _ma_check_fill(
    py: Python<'_>,
    value: Option<&Obj<'_>>,
    dtype: &Obj<'_>,
) -> PyResult<Py<PyAny>> {
    let d = to_dtype(dtype)?;
    let Some(value) = value else {
        let e = guard(py, "fill_value", || ma::default_fill_value(d))?;
        let to = if d.is_unsigned() {
            DType::U64
        } else {
            e.dtype()
        };
        return new(py, guard(py, "fill_value", || e.to_array(to))?);
    };
    let text = value.is_instance_of::<PyString>();
    if d.fields().is_some() {
        let whole = value.is_instance_of::<PyArray>()
            || is_scalar(value)? && value.getattr("dtype")?.getattr("kind")?.eq("V")?;
        let r = if whole {
            let a = array(value)?;
            guard(py, "fill_value", || a.astype(d)?.try_copy(numers::Order::C))?
        } else {
            let fill = record_fill(value)?;
            guard(py, "fill_value", || ma::record_fill_value(&fill, d))?
        };
        return new(py, r);
    }
    if text
        && !matches!(
            d,
            DType::Str(_) | DType::Bytes(_) | DType::Opaque { .. } | DType::VString(_)
        )
    {
        return Err(PyTypeError::new_err(format!(
            "Cannot set fill value of string with array of dtype {}",
            dtype.str()?
        )));
    }
    let refuse = || {
        Ok::<_, PyErr>(PyTypeError::new_err(format!(
            "Cannot convert fill_value {} to dtype {}",
            value.str()?,
            dtype.str()?
        )))
    };
    let made = to_array(value, Some(d)).and_then(|(a, _)| {
        let lost = match element_of(value)? {
            Some(Element::Scalar(s)) => Array::from_scalar(s).is_ok_and(|s| loses(&s, d)),
            _ => loses(&a, d),
        };
        if lost {
            return Err(PyValueError::new_err("cannot convert float to integer"));
        }
        guard(py, "fill_value", || a.astype(d)?.try_copy(numers::Order::C))
    });
    match made {
        Ok(a) => new(py, a),
        Err(e)
            if e.is_instance_of::<PyOverflowError>(py) || e.is_instance_of::<PyValueError>(py) =>
        {
            Err(refuse()?)
        }
        Err(e) => Err(e),
    }
}

/// `mask_or` of two masks (`None` for `nomask`), and with `shrink` `None` if nothing is masked.
#[pyfunction]
#[pyo3(signature = (m1, m2=None, shrink=true))]
pub fn _ma_mask_or(
    py: Python<'_>,
    m1: Option<&Obj<'_>>,
    m2: Option<&Obj<'_>>,
    shrink: bool,
) -> PyResult<Py<PyAny>> {
    let (a, b) = (mask(m1)?, mask(m2)?);
    let r = guard(py, "mask_or", || {
        let m = ma::mask_or(a.as_ref(), b.as_ref())?;
        match m {
            Some(m) => ma::make_mask(&m, shrink),
            None => Ok(None),
        }
    })?;
    match r {
        Some(m) => new(py, m),
        None => Ok(py.None()),
    }
}

/// The slices of the runs of `value` in the flat mask.
#[pyfunction]
pub fn _ma_runs(py: Python<'_>, mask: &Obj<'_>, value: bool) -> PyResult<Py<PyAny>> {
    let m = array(mask)?;
    runs_of(guard(py, "runs", || ma::runs(&m, value))?, py)
}

/// The slices of the unmasked runs in every lane of a 2-d mask along `axis`.
#[pyfunction]
pub fn _ma_lane_runs(py: Python<'_>, mask: &Obj<'_>, axis: isize) -> PyResult<Vec<Py<PyAny>>> {
    let m = array(mask)?;
    guard(py, "notmasked_contiguous", || ma::lane_runs(&m, axis))?
        .into_iter()
        .map(|v| runs_of(v, py))
        .collect()
}

/// The indices of the first and of the last unmasked elements along `axis`.
#[pyfunction]
pub fn _ma_edges(py: Python<'_>, mask: &Obj<'_>, axis: isize) -> PyResult<Py<PyAny>> {
    let m = array(mask)?;
    let ends = guard(py, "notmasked_edges", || ma::edges(&m, axis))?
        .into_iter()
        .map(|v| {
            let v = v
                .into_iter()
                .map(|a| new(py, a))
                .collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, v)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, ends)?.into_any().unbind())
}

type PyPair<'py> = (Obj<'py>, Obj<'py>);

fn unpair(p: &PyPair<'_>) -> PyResult<MaskedArray> {
    masked(&p.0, Some(&p.1))
}

/// `x`, `y` and the weights of `numpy.ma.polyfit` without the masked points.
#[pyfunction]
#[pyo3(signature = (x, y, w=None))]
pub fn _ma_fit_points(
    py: Python<'_>,
    x: PyPair<'_>,
    y: PyPair<'_>,
    w: Option<PyPair<'_>>,
) -> PyResult<(Pair, Option<Py<PyAny>>)> {
    let (x, y) = (unpair(&x)?, unpair(&y)?);
    let w = w.as_ref().map(unpair).transpose()?;
    let (x, y, w) = guard(py, "polyfit", || ma::fit_points(&x, &y, w.as_ref()))?;
    Ok((
        (new(py, x)?, new(py, y)?),
        w.map(|w| new(py, w)).transpose()?,
    ))
}

/// `numpy.ma.unique`: the values, where each was first, and where each element went.
#[pyfunction]
pub fn _ma_unique(py: Python<'_>, a: PyPair<'_>) -> PyResult<(Pair, Py<PyAny>, Py<PyAny>)> {
    let a = unpair(&a)?;
    let (values, first, inverse) = guard(py, "unique", || ma::unique(&a))?;
    Ok((pair(py, values)?, new(py, first)?, new(py, inverse)?))
}

/// The set operation `name` of two masked arrays.
#[pyfunction]
#[pyo3(signature = (name, a, b, assume_unique=false, invert=false))]
pub fn _ma_sets(
    py: Python<'_>,
    name: &str,
    a: PyPair<'_>,
    b: PyPair<'_>,
    assume_unique: bool,
    invert: bool,
) -> PyResult<Pair> {
    let (a, b) = (unpair(&a)?, unpair(&b)?);
    let r = guard(py, name, || match name {
        "intersect1d" => ma::intersect1d(&a, &b, assume_unique),
        "setxor1d" => ma::setxor1d(&a, &b, assume_unique),
        "setdiff1d" => ma::setdiff1d(&a, &b, assume_unique),
        "in1d" => ma::in1d(&a, &b, assume_unique, invert),
        _ => ma::union1d(&a, &b),
    })?;
    pair(py, r)
}

/// `numpy.ma.ediff1d`.
#[pyfunction]
#[pyo3(signature = (a, end=None, begin=None))]
pub fn _ma_ediff1d(
    py: Python<'_>,
    a: PyPair<'_>,
    end: Option<PyPair<'_>>,
    begin: Option<PyPair<'_>>,
) -> PyResult<Pair> {
    let a = unpair(&a)?;
    let end = end.as_ref().map(unpair).transpose()?;
    let begin = begin.as_ref().map(unpair).transpose()?;
    pair(
        py,
        guard(py, "ediff1d", || {
            ma::ediff1d(&a, end.as_ref(), begin.as_ref())
        })?,
    )
}

/// The elements as `numpy.array2string` prints them, `shown` for masked ones.
#[pyfunction]
pub fn _ma_format(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    shown: &str,
    separator: &str,
    prefix: &str,
) -> PyResult<String> {
    let x = masked(data, mask)?;
    // NumPy prints them as the Python objects they are.
    let word = |e: Element| match element_builtin(py, e).and_then(|o| Ok(o.repr()?.to_string())) {
        Ok(s) => s,
        Err(e) => format!("<{e}>"),
    };
    let o = numers::get_printoptions();
    ma::to_string(&x, &o, separator, prefix, shown, &word)
        .map_err(|e| crate::error::to_py(py, e, "array2string"))
}

/// `numpy.ma.cov` (`corr` false) or `numpy.ma.corrcoef` of `(data, mask)` pairs; `None` for a
/// correlation of one number, which is `masked`.
#[pyfunction]
#[pyo3(signature = (x, y=None, rowvar=true, ddof=1, corr=false))]
pub fn _ma_cov(
    py: Python<'_>,
    x: (Obj<'_>, Obj<'_>),
    y: Option<(Obj<'_>, Obj<'_>)>,
    rowvar: bool,
    ddof: i64,
    corr: bool,
) -> PyResult<Option<Pair>> {
    let x = masked(&x.0, Some(&x.1))?;
    let y = match y {
        Some((d, m)) => Some(masked(&d, Some(&m))?),
        None => None,
    };
    let r = guard(py, "cov", || {
        if corr {
            ma::corrcoef(&x, y.as_ref(), rowvar)
        } else {
            ma::cov(&x, y.as_ref(), rowvar, ddof).map(Some)
        }
    })?;
    r.map(|r| pair(py, r)).transpose()
}

// The functions of NumPy and `numpy.ma` that take masked arrays. An operand is `(data, mask)`.

type Operands<'py> = (Obj<'py>, Obj<'py>);

fn operand_of(p: &Operands<'_>) -> PyResult<MaskedArray> {
    masked(&p.0, Some(&p.1))
}

fn optional(py: Python<'_>, a: Option<Array>) -> PyResult<Py<PyAny>> {
    match a {
        Some(a) => new(py, a),
        None => Ok(py.None()),
    }
}

/// `numpy.ma.where(condition, x, y)`; `None` for `x` or `y` is `masked`.
#[pyfunction]
pub fn _ma_where(
    py: Python<'_>,
    condition: Operands<'_>,
    x: Option<Operands<'_>>,
    y: Option<Operands<'_>>,
) -> PyResult<Pair> {
    let cond = operand_of(&condition)?;
    let x = x.as_ref().map(operand_of).transpose()?;
    let y = y.as_ref().map(operand_of).transpose()?;
    let r = guard(py, "where", || ma::select(&cond, x.as_ref(), y.as_ref()))?;
    pair(py, r)
}

/// `numpy.ma.choose`; `None` in `choices` is `masked`.
#[pyfunction]
pub fn _ma_choose(
    py: Python<'_>,
    indices: Operands<'_>,
    #[pyo3(from_py_with = sized)] choices: Vec<Option<Operands<'_>>>,
    mode: &str,
) -> PyResult<Pair> {
    let at = operand_of(&indices)?;
    let choices = choices
        .iter()
        .map(|c| c.as_ref().map(operand_of).transpose())
        .collect::<PyResult<Vec<_>>>()?;
    let mode = index_mode(mode)?;
    let r = guard(py, "choose", || ma::choose(&at, &choices, mode))?;
    pair(py, r)
}

/// `numpy.ma.convolve` or, with `correlate`, `numpy.ma.correlate`.
#[pyfunction]
pub fn _ma_convolve(
    py: Python<'_>,
    a: Operands<'_>,
    v: Operands<'_>,
    mode: &Obj<'_>,
    correlate: bool,
    propagate: bool,
) -> PyResult<Pair> {
    let (a, v, mode) = (operand_of(&a)?, operand_of(&v)?, conv_mode(mode)?);
    let r = guard(py, "convolve", || {
        ma::convolve(&a, &v, mode, correlate, propagate)
    })?;
    pair(py, r)
}

/// The `n`-th differences of a masked array.
#[pyfunction]
pub fn _ma_diff(
    py: Python<'_>,
    a: Operands<'_>,
    n: usize,
    axis: isize,
    prepend: Option<Operands<'_>>,
    append: Option<Operands<'_>>,
) -> PyResult<Pair> {
    let a = operand_of(&a)?;
    let prepend = prepend.as_ref().map(operand_of).transpose()?;
    let append = append.as_ref().map(operand_of).transpose()?;
    let r = guard(py, "diff", || {
        ma::diff(&a, n, axis, prepend.as_ref(), append.as_ref())
    })?;
    pair(py, r)
}

/// `numpy.ma.allclose`.
#[pyfunction]
pub fn _ma_allclose(
    py: Python<'_>,
    a: Operands<'_>,
    b: Operands<'_>,
    masked_equal: bool,
    rtol: &Obj<'_>,
    atol: &Obj<'_>,
) -> PyResult<Py<PyAny>> {
    let (a, b) = (operand_of(&a)?, operand_of(&b)?);
    let tolerance = |t: &Obj<'_>| {
        Operand::of(t)?.ok_or_else(|| PyTypeError::new_err("allclose: unsupported tolerance"))
    };
    let (rtol, atol) = (tolerance(rtol)?, tolerance(atol)?);
    let r = guard(py, "allclose", || {
        ma::allclose(&a, &b, masked_equal, rtol.input(None), atol.input(None))
    })?;
    crate::scalar::to_py(py, Scalar::Bool(r))
}

/// `numpy.ma.putmask`; the mask afterwards.
#[pyfunction]
pub fn _ma_putmask(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    hard: bool,
    condition: Operands<'_>,
    values: Operands<'_>,
) -> PyResult<Py<PyAny>> {
    let mut x = masked_kept(data, mask)?;
    x.hard_mask = hard;
    let (cond, values) = (operand_of(&condition)?, operand_of(&values)?);
    guard(py, "putmask", || {
        crate::ffi::masked_putmask(&mut x, &cond, &values)
    })?;
    match (x.mask, mask) {
        (Some(m), Some(old)) if !old.is_none() && array(old)?.shares_storage(&m) => {
            Ok(old.clone().unbind())
        }
        (m, _) => optional(py, m),
    }
}

/// `numpy.ma.take`.
#[pyfunction]
pub fn _ma_take(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    indices: &Obj<'_>,
    indices_mask: Option<&Obj<'_>>,
    axis: Option<isize>,
    mode: &str,
) -> PyResult<Pair> {
    let x = masked(data, mask)?;
    let at = masked_with(index_array(indices)?, self::mask(indices_mask)?, py)?;
    let mode = index_mode(mode)?;
    let r = guard(py, "take", || x.take(&at, axis, mode))?;
    pair(py, r)
}

fn masked_with(data: Array, mask: Option<Array>, py: Python<'_>) -> PyResult<MaskedArray> {
    guard(py, "masked_array", || MaskedArray::new(data, mask))
}

/// `numpy.argwhere` of a masked array.
#[pyfunction]
pub fn _ma_argwhere(py: Python<'_>, data: &Obj<'_>, mask: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let x = masked(data, mask)?;
    new(py, guard(py, "argwhere", || x.argwhere())?)
}

/// `numpy.nansum`, `nanmax`, `nanmean` and the like of a masked array.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _ma_nan(
    py: Python<'_>,
    kind: &str,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<&Obj<'_>>,
    keepdims: bool,
    ddof: f64,
    dtype: Option<&Obj<'_>>,
) -> PyResult<Pair> {
    let (what, warning) = match kind {
        "nansum" => (NanOp::Sum, c""),
        "nanprod" => (NanOp::Prod, c""),
        "nanmin" => (NanOp::Min, c"All-NaN slice encountered"),
        "nanmax" => (NanOp::Max, c"All-NaN slice encountered"),
        "nanmean" => (NanOp::Mean, c"Mean of empty slice"),
        "nanvar" => (NanOp::Var, c"Degrees of freedom <= 0 for slice."),
        "nanstd" => (NanOp::Std, c"Degrees of freedom <= 0 for slice."),
        _ => return Err(PyValueError::new_err(format!("no nan reduction {kind}"))),
    };
    let x = masked(data, mask)?;
    let axes = axes_of(axis)?;
    let opts = ReduceOptions {
        keepdims,
        ddof,
        dtype: dtype_opt(dtype)?,
        ..Default::default()
    };
    let (r, only_nans) = guard(py, kind, || x.nan_reduce(what, axes.as_deref(), opts))?;
    if only_nans {
        PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), warning, 1)?;
    }
    pair(py, r)
}

/// `numpy.nanargmin` or, with `largest`, `nanargmax` of a masked array.
#[pyfunction]
pub fn _ma_nanarg(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<isize>,
    keepdims: bool,
    largest: bool,
) -> PyResult<Py<PyAny>> {
    let x = masked(data, mask)?;
    let r = guard(py, "nanarg", || x.nan_arg(largest, axis, keepdims))?;
    result(py, r, None)
}

/// `numpy.nancumsum` or `nancumprod` of a masked array.
#[pyfunction]
pub fn _ma_nancum(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<isize>,
    multiply: bool,
) -> PyResult<Pair> {
    let x = masked(data, mask)?;
    pair(
        py,
        guard(py, "nancumsum", || x.nan_cumulate(axis, multiply))?,
    )
}

/// `numpy.average` of a masked array: `((data, mask), sum of the weights)`.
#[pyfunction]
pub fn _ma_plain_average(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: Option<&Obj<'_>>,
    axis: Option<&Obj<'_>>,
    weights: Option<Operands<'_>>,
    keepdims: bool,
) -> PyResult<(Pair, Py<PyAny>)> {
    let x = masked(data, mask)?;
    let w = weights.as_ref().map(operand_of).transpose()?;
    let axes = axes_of(axis)?;
    let (avg, sum) = guard(py, "average", || {
        x.plain_average(w.as_ref(), axes.as_deref(), keepdims)
    })
    .map_err(|e| {
        let w = w.as_ref().map(|w| &w.data);
        crate::stats::average_error(py, e, x.shape(), w, axes.is_some())
    })?;
    Ok((pair(py, avg)?, new(py, sum)?))
}

/// `numpy.kron` of masked arrays.
#[pyfunction]
pub fn _ma_kron(py: Python<'_>, a: Operands<'_>, b: Operands<'_>) -> PyResult<Pair> {
    let (a, b) = (operand_of(&a)?, operand_of(&b)?);
    pair(py, guard(py, "kron", || MaskedArray::kron(&a, &b))?)
}

/// `numpy.gradient` of a masked array: a list of `(data, mask)`.
#[pyfunction]
#[pyo3(signature = (data, mask, *varargs, axis=None, edge_order=1))]
pub fn _ma_gradient(
    py: Python<'_>,
    data: &Obj<'_>,
    mask: &Obj<'_>,
    varargs: &Bound<'_, PyTuple>,
    axis: Option<&Obj<'_>>,
    edge_order: usize,
) -> PyResult<Vec<Pair>> {
    let x = masked(data, Some(mask))?;
    let (axes, spacing) = crate::math::gradient_args(&x.data, varargs, axis)?;
    let parts = guard(py, "gradient", || x.gradient(&spacing, &axes, edge_order))?;
    parts.into_iter().map(|p| pair(py, p)).collect()
}

/// The names and columns of a text file for `numpy.ma.mrecords.fromtextfile`, and whether
/// `dtypes` did not fit them.
#[pyfunction]
pub fn _ma_from_text(
    py: Python<'_>,
    text: &str,
    delimiter: Option<&str>,
    comment: &str,
    missing: &str,
    #[pyo3(from_py_with = sized)] dtypes: Option<Vec<Obj<'_>>>,
) -> PyResult<(Vec<String>, Vec<Pair>, bool)> {
    let dtypes = dtypes
        .map(|t| t.iter().map(to_dtype).collect::<PyResult<Vec<_>>>())
        .transpose()?;
    let t = guard(py, "fromtextfile", || {
        ma::from_text(text, delimiter, comment, missing, dtypes.as_deref())
    })?;
    let columns = t
        .columns
        .into_iter()
        .map(|c| pair(py, c))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((t.names, columns, t.ignored_dtypes))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_ma_new, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_ufunc, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_count, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_filled, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_compressed, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_cumulate, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_getitem, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_setitem, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_inplace, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_wrap_ufunc, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_argsort, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_sort, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_join, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_dot, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_fix_invalid, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_average, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_median, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_compress_nd, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_mask_rowcols, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_masked_where, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_fill_value, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_mask_or, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_runs, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_cov, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_mask_dtype, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_record_mask, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_compare_records, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_compared, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_check_fill, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_lane_runs, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_edges, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_fit_points, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_unique, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_sets, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_ediff1d, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_format, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_where, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_choose, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_convolve, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_diff, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_allclose, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_putmask, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_take, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_argwhere, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_nan, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_nanarg, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_nancum, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_plain_average, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_kron, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(_ma_from_text, m)?)?;
    Ok(())
}
