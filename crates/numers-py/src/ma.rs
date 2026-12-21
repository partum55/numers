//! `numers.ma`: the masked arrays of `numers::ma`. A masked array crosses as its data (an
//! `Array`) and its mask (an `Array` of `bool`, or `None` for `nomask`); `numers.ma` keeps them.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

use numers::ma::{self, MaskedArray, Operand as MaskedOperand, RecordFill};
use numers::reduce::{ReduceOptions, Reduction};
use numers::shape::JoinMode;
use numers::ufunc::Ufunc;
use numers::{Array, DType, Element, Scalar};

use crate::array::{PyArray, axes_of, result};
use crate::convert::{index_key, to_array};
use crate::dtype::{PyDType, to_dtype};
use crate::error::guard;
use crate::methods::dtype_opt;
use crate::scalar::{Operand, element_builtin, element_of, element_to_py, is_scalar};

type Obj<'py> = Bound<'py, PyAny>;
/// Data and mask, as they go back to Python.
type Pair = (Py<PyAny>, Py<PyAny>);

fn array(obj: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(obj, None)?.0)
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
    pair(py, masked(data, mask)?)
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

/// Where the operands of the ufunc `name` are out of its domain, and the value NumPy puts there.
#[pyfunction]
#[pyo3(signature = (name, *ops))]
pub fn _ma_domain(
    py: Python<'_>,
    name: &str,
    ops: &Bound<'_, PyTuple>,
) -> PyResult<Option<(Py<PyAny>, f64)>> {
    let Some(op) = Ufunc::ALL
        .iter()
        .copied()
        .find(|u| u.name().to_str() == Ok(name))
    else {
        return Ok(None);
    };
    let ops = ops
        .iter()
        .map(|o| Operand::of(&o))
        .collect::<PyResult<Option<Vec<_>>>>()?;
    let ops = ops.ok_or_else(|| PyTypeError::new_err(format!("{name}: unsupported operand")))?;
    let inputs: Vec<_> = ops.iter().map(|o| o.input(None)).collect();
    guard(py, name, || ma::domain(op, &inputs))?
        .map(|(d, fill)| Ok((new(py, d)?, fill)))
        .transpose()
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
    let mut x = masked(data, mask)?;
    let d = Operand::of(&other.0)?
        .ok_or_else(|| PyTypeError::new_err(format!("{name}: unsupported operand")))?;
    let om = self::mask(Some(&other.1))?;
    let had = x.mask.is_some();
    guard(py, name, || {
        x.apply_inplace(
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
    let x = masked(data, mask)?;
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
    let x = masked(data.as_any(), mask)?;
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
    let mut x = masked(data, mask)?;
    x.hard_mask = hard;
    let key = index_key(key)?;
    let v = match value {
        Some(v) => Some(masked(v, value_mask)?),
        None => None,
    };
    guard(py, "setitem", || match &v {
        Some(v) if masked_key => x.set_by_masked_key(&key, v),
        _ => x.set(&key, v.as_ref()),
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
    order: Vec<String>,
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
    order: Vec<String>,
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
    pairs: Vec<(Obj<'_>, Obj<'_>)>,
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
    let x = masked(data, mask)?;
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
            guard(py, "fill_value", || a.astype(d))?.copy(numers::Order::C)
        } else {
            let fill = record_fill(value)?;
            guard(py, "fill_value", || ma::record_fill_value(&fill, d))?
        };
        return new(py, r);
    }
    if text && !matches!(d, DType::Str(_) | DType::Bytes(_) | DType::Opaque { .. }) {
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
        guard(py, "fill_value", || Ok(a.astype(d)?.copy(numers::Order::C)))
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
    m.add_function(wrap_pyfunction!(_ma_domain, m)?)?;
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
    Ok(())
}
