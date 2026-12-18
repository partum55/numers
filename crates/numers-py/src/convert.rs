//! Python objects to arrays and back: `asarray` (zero-copy for buffers and
//! `__array_interface__`), nested sequences with NumPy's dtype discovery, `tolist`, index keys and
//! the creation functions.
#![forbid(unsafe_code)]

use pyo3::exceptions::{
    PyIndexError, PyOverflowError, PyTypeError, PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::{
    PyBytes, PyComplex, PyDict, PyEllipsis, PyFloat, PyInt, PyList, PySequence, PySlice, PyString,
    PyTuple,
};

use numers::index::IndexItem;
use numers::{Array, CopyOrder, DType, INTP, MAX_NDIM, Order, Scalar};

use crate::array::PyArray;
use crate::dtype::{check_numeric, to_dtype};
use crate::error::{guard, unsupported};
use crate::scalar::{builtin, coerce, infer, is_scalar};

/// `obj` as an array, without copying buffers and `__array_interface__` data; the second item is
/// the object that owns the memory, if it is not the new array. `dtype` is only used for Python
/// numbers and sequences, which are made in it; other inputs keep their dtype.
pub fn to_array(
    obj: &Bound<'_, PyAny>,
    dtype: Option<DType>,
) -> PyResult<(Array, Option<Py<PyAny>>)> {
    let py = obj.py();
    if let Ok(a) = obj.cast::<PyArray>() {
        return Ok((a.borrow().inner.clone(), Some(obj.clone().unbind())));
    }
    if let Some(s) = infer(obj)? {
        let s = match dtype {
            Some(d) => coerce(obj, d)?,
            None => s,
        };
        return Ok((guard(py, "array", || Array::from_scalar(s))?, None));
    }
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(unsupported("str and bytes (Wave C6)"));
    }
    if let Ok(it) = obj.cast::<crate::flat::FlatIter>() {
        return it.borrow().ravel(py);
    }
    if let Some(a) = foreign(obj)? {
        return Ok((a, Some(obj.clone().unbind())));
    }
    if let Ok(made) = obj.call_method0("__array__") {
        let a = foreign(&made)?.ok_or_else(|| unsupported(crate::error::repr(&made)))?;
        return Ok((a, Some(made.unbind())));
    }
    if obj.cast::<PySequence>().is_ok() && !obj.is_instance_of::<PyDict>() {
        return Ok((from_sequence(obj, dtype, MAX_NDIM)?, None));
    }
    Err(PyTypeError::new_err(format!(
        "unsupported dtype: object (cannot make an array of {})",
        crate::error::repr(&obj.get_type().into_any())
    )))
}

/// A zero-copy array on the PEP 3118 buffer or the `__array_interface__` of `obj`.
pub fn foreign(obj: &Bound<'_, PyAny>) -> PyResult<Option<Array>> {
    if let Some(a) = crate::ffi::from_buffer(obj)? {
        return Ok(Some(a));
    }
    crate::ffi::from_interface(obj)
}

enum Leaf<'py> {
    Obj(Bound<'py, PyAny>),
    Elem(Scalar),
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

/// Walks nested lists and tuples: the shape, and the leaves in C order.
fn discover<'py>(
    obj: &Bound<'py, PyAny>,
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
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let seq = obj.cast::<PySequence>()?;
        let n = seq.len()?;
        if depth == MAX_NDIM {
            return Err(numers_err(obj.py(), numers::Error::TooManyDims(depth + 1)));
        }
        if depth == ndmax {
            return Err(too_deep());
        }
        if leaf_depth.is_some_and(|d| d <= depth) {
            return Err(ragged(shape, depth));
        }
        if depth == shape.len() {
            shape.push(n);
        } else if shape[depth] != n {
            return Err(ragged(shape, depth));
        }
        if n == 0 {
            check_leaf(depth + 1, &[], shape, leaf_depth)?;
        }
        for item in seq.try_iter()? {
            discover(&item?, depth + 1, ndmax, shape, leaf_depth, leaves)?;
        }
        return Ok(());
    }
    if infer(obj)?.is_some() {
        check_leaf(depth, &[], shape, leaf_depth)?;
        leaves.push(Leaf::Obj(obj.clone()));
        return Ok(());
    }
    let a = to_array(obj, None)?.0;
    if depth + a.ndim() > ndmax && ndmax < MAX_NDIM {
        return Err(too_deep());
    }
    check_leaf(depth, a.shape(), shape, leaf_depth)?;
    a.for_each_scalar(|_, s| leaves.push(Leaf::Elem(s)))
        .map_err(|e| numers_err(obj.py(), e))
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
fn from_sequence(obj: &Bound<'_, PyAny>, dtype: Option<DType>, ndmax: usize) -> PyResult<Array> {
    let py = obj.py();
    let (mut shape, mut leaf_depth, mut leaves) = (Vec::new(), None, Vec::new());
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        discover(obj, 0, ndmax, &mut shape, &mut leaf_depth, &mut leaves)?;
    } else {
        // Another sequence (a `range`): its items, one level.
        let list = PyList::new(py, obj.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
        discover(
            list.as_any(),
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
                    Leaf::Obj(o) => infer(o)?.expect("checked in discover").dtype(),
                    Leaf::Elem(s) => s.dtype(),
                };
                found = Some(match found {
                    Some(f) => numers::promote_types(f, d).map_err(|e| numers_err(py, e))?,
                    None => d,
                });
            }
            found.unwrap_or(DType::F64)
        }
    };
    let dtype = check_numeric(dtype)?;
    let out = guard(py, "array", || Array::zeros(dtype, &shape, Order::C))?;
    let flat = out
        .reshape(&[out.len()])
        .expect("a new array is contiguous");
    for (i, leaf) in leaves.iter().enumerate() {
        let s = match leaf {
            Leaf::Obj(o) => coerce(o, dtype)?,
            Leaf::Elem(s) => s.cast_unsafe(dtype).map_err(|e| numers_err(py, e))?,
        };
        flat.set_scalar(&[i], s).map_err(|e| numers_err(py, e))?;
    }
    Ok(out)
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

/// `numers.array` and `numers.asarray`: `copy=None` copies only when needed, `False` never.
#[pyfunction]
#[pyo3(signature = (obj, dtype=None, copy=None, order=None, ndmin=0, ndmax=MAX_NDIM as isize))]
pub fn _asarray<'py>(
    obj: &Bound<'py, PyAny>,
    dtype: Option<&Bound<'py, PyAny>>,
    copy: Option<bool>,
    order: Option<&str>,
    ndmin: usize,
    ndmax: isize,
) -> PyResult<Bound<'py, PyAny>> {
    let py = obj.py();
    let want = dtype.map(to_dtype).transpose()?;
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
    let nested = obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>();
    let (a, base) = if nested && ndmax < MAX_NDIM {
        (from_sequence(obj, want, ndmax)?, None)
    } else {
        to_array(obj, want)?
    };
    let cast = want.is_some_and(|d| d != a.dtype());
    let reorder = match order {
        CopyOrder::C => !a.is_c_contiguous(),
        CopyOrder::F => !a.is_f_contiguous(),
        _ => false,
    };
    if copy == Some(false) && (cast || reorder) {
        return Err(PyValueError::new_err(
            "Unable to avoid copy while creating an array as requested.",
        ));
    }
    let mut out = a.clone();
    if cast {
        out = guard(py, "astype", || out.astype(want.expect("cast")))?;
    }
    if reorder || (copy == Some(true) && base.is_some() && !cast) {
        out = out.copy_with(order);
    }
    let changed = cast || reorder || (copy == Some(true) && base.is_some()) || out.ndim() < ndmin;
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
        Ok(_) if !changed => Ok(obj.clone()),
        Ok(arr) => Ok(Bound::new(py, PyArray::derived(arr, out))?.into_any()),
        Err(_) => {
            let base = base.filter(|_| out.shares_storage(&a));
            Ok(Bound::new(py, PyArray { inner: out, base })?.into_any())
        }
    }
}

/// `a.tolist()`: nested lists of Python numbers.
pub fn tolist<'py>(py: Python<'py>, a: &Array) -> PyResult<Bound<'py, PyAny>> {
    let mut flat = Vec::with_capacity(a.len());
    let mut err = None;
    a.for_each_scalar(|_, s| match builtin(py, s) {
        Ok(v) => flat.push(v),
        Err(e) => err = Some(e),
    })
    .map_err(|e| numers_err(py, e))?;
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

/// An index key (`a[1, ::2, None, ..., mask]`) as core index items.
pub fn index_key(key: &Bound<'_, PyAny>) -> PyResult<Vec<IndexItem>> {
    match key.cast::<PyTuple>() {
        Ok(t) => t.iter().map(|k| index_item(&k)).collect(),
        Err(_) => Ok(vec![index_item(key)?]),
    }
}

pub fn index_item(k: &Bound<'_, PyAny>) -> PyResult<IndexItem> {
    let py = k.py();
    if k.is_none() {
        return Ok(IndexItem::NewAxis);
    }
    if k.is_instance_of::<PyEllipsis>() {
        return Ok(IndexItem::Ellipsis);
    }
    if let Ok(s) = k.cast::<PySlice>() {
        let part = |name| -> PyResult<Option<isize>> { s.getattr(name)?.extract() };
        return Ok(IndexItem::Slice {
            start: part("start")?,
            stop: part("stop")?,
            step: part("step")?,
        });
    }
    let integral = !k.is_instance_of::<PyFloat>()
        && !k.is_instance_of::<PyComplex>()
        && !k.is_instance_of::<pyo3::types::PyBool>()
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
        d if d.is_integer() => Ok(IndexItem::IntArray(a)),
        _ if a.is_empty() && !is_scalar(k)? => {
            Ok(IndexItem::IntArray(guard(py, "index", || a.astype(INTP))?))
        }
        _ => Err(invalid()),
    }
}

pub fn shape_of(shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let dims: Vec<i64> = match shape.extract::<i64>() {
        Ok(n) => vec![n],
        Err(_) => shape.extract()?,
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

#[pyfunction]
#[pyo3(signature = (shape, dtype=None, order="C"))]
pub fn zeros(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: &str,
) -> PyResult<Py<PyArray>> {
    let (shape, dtype, order) = (shape_of(shape)?, dtype_or_float(dtype)?, layout(order)?);
    new_array(
        py,
        guard(py, "zeros", || Array::zeros(dtype, &shape, order))?,
    )
}

#[pyfunction]
#[pyo3(signature = (shape, dtype=None, order="C"))]
pub fn ones(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: &str,
) -> PyResult<Py<PyArray>> {
    let (shape, dtype, order) = (shape_of(shape)?, dtype_or_float(dtype)?, layout(order)?);
    new_array(py, guard(py, "ones", || Array::ones(dtype, &shape, order))?)
}

#[pyfunction]
#[pyo3(signature = (shape, dtype=None, order="C"))]
pub fn empty(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: &str,
) -> PyResult<Py<PyArray>> {
    let (shape, dtype, order) = (shape_of(shape)?, dtype_or_float(dtype)?, layout(order)?);
    new_array(
        py,
        guard(py, "empty", || Array::empty(dtype, &shape, order))?,
    )
}

fn dtype_or_float(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<DType> {
    check_numeric(dtype.map_or(Ok(DType::F64), to_dtype)?)
}

#[pyfunction]
#[pyo3(signature = (shape, fill_value, dtype=None, order="C"))]
pub fn full(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    fill_value: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: &str,
) -> PyResult<Py<PyArray>> {
    let (shape, order) = (shape_of(shape)?, layout(order)?);
    let dtype = match dtype {
        Some(d) => check_numeric(to_dtype(d)?)?,
        None => to_array(fill_value, None)?.0.dtype(),
    };
    if infer(fill_value)?.is_some() {
        let value = coerce(fill_value, dtype)?;
        let out = guard(py, "full", || Array::full(dtype, &shape, value, order))?;
        return new_array(py, out);
    }
    let out = guard(py, "full", || Array::empty(dtype, &shape, order))?;
    set(py, &out, &[IndexItem::Ellipsis], fill_value)?;
    new_array(py, out)
}

/// `a[key] = value` on the core array.
pub fn set(py: Python<'_>, a: &Array, key: &[IndexItem], value: &Bound<'_, PyAny>) -> PyResult<()> {
    use numers::index::IndexValue;
    if infer(value)?.is_some() {
        let s = coerce(value, a.dtype())?;
        return guard(py, "setitem", || a.set(key, IndexValue::Scalar(s)));
    }
    let element = key.len() == a.ndim() && key.iter().all(|k| matches!(k, IndexItem::Int(_)));
    let nested =
        !element && (value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>());
    let check = |depth| guard(py, "setitem", || a.check_sequence_assignment(key, depth));
    let v = match to_array(value, Some(a.dtype())) {
        Ok(v) => v.0,
        Err(e) => {
            if nested {
                check(nesting(value)?)?;
            }
            return Err(e);
        }
    };
    if v.ndim() > 0 && element {
        return Err(PyValueError::new_err(
            "setting an array element with a sequence.",
        ));
    }
    if nested {
        check(v.ndim())?;
    }
    guard(py, "setitem", || a.set(key, IndexValue::Array(&v)))
}

/// How many axes nested lists and tuples reach, counting those of arrays inside them: deeper
/// than the shape NumPy would find where they are ragged.
fn nesting(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let mut deepest = 0;
        for item in obj.try_iter()? {
            deepest = deepest.max(nesting(&item?)?);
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

#[pyfunction]
#[pyo3(signature = (start=None, stop=None, step=None, dtype=None))]
pub fn arange(
    py: Python<'_>,
    start: Option<&Bound<'_, PyAny>>,
    stop: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
    dtype: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyArray>> {
    let number = |o: &Bound<'_, PyAny>| {
        let s = infer(o).map_err(|e| match e.is_instance_of::<PyOverflowError>(py) {
            true => PyValueError::new_err("Maximum allowed size exceeded"),
            false => e,
        })?;
        s.ok_or_else(|| {
            PyTypeError::new_err(format!(
                "unsupported arange value {}",
                crate::error::repr(o)
            ))
        })
    };
    let (start, stop) = match (start, stop) {
        (Some(start), Some(stop)) => (number(start)?, number(stop)?),
        (None, Some(stop)) | (Some(stop), None) => (Scalar::I64(0), number(stop)?),
        (None, None) => {
            return Err(PyTypeError::new_err(
                "arange() requires stop to be specified.",
            ));
        }
    };
    let step = step.map_or(Ok(Scalar::I64(1)), number)?;
    let dtype = dtype.map(to_dtype).transpose()?;
    new_array(
        py,
        crate::error::run(py, "arange", || {
            numers::create::arange(start, stop, step, dtype)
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
