//! Shape and manipulation functions (`concatenate`, `split`, `flip`, `roll`, `where`, ...): each
//! converts its arguments and calls one core function.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use numers::Array;
use numers::shape::{Block, JoinMode};

use crate::array::{PyArray, axes_of, result};
use crate::convert::to_array;
use crate::error::{broadcast_error, guard};
use crate::scalar::Operand;

type Obj<'py> = Bound<'py, PyAny>;

/// `obj` as a `numers.Array` object (itself if it is one), so views can keep it as `base`.
pub fn arr<'py>(obj: &Obj<'py>) -> PyResult<Bound<'py, PyArray>> {
    Ok(crate::convert::_asarray(obj, None, None, None, 0)?.cast_into()?)
}

fn view(parent: &Bound<'_, PyArray>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(Py::new(parent.py(), PyArray::derived(parent, a))?.into_any())
}

fn arrays(seq: &Obj<'_>) -> PyResult<Vec<Array>> {
    seq.try_iter()?
        .map(|x| to_array(&x?, None).map(|a| a.0))
        .collect()
}

fn ints(obj: &Obj<'_>) -> PyResult<Vec<isize>> {
    obj.extract::<isize>()
        .map(|i| vec![i])
        .or_else(|_| obj.extract())
}

fn sizes(obj: &Obj<'_>) -> PyResult<Vec<usize>> {
    ints(obj)?
        .into_iter()
        .map(|n| {
            usize::try_from(n)
                .map_err(|_| PyValueError::new_err("negative dimensions are not allowed"))
        })
        .collect()
}

fn views<'py>(parent: &Bound<'py, PyArray>, parts: Vec<Array>) -> PyResult<Bound<'py, PyList>> {
    let items = parts
        .into_iter()
        .map(|p| view(parent, p))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(parent.py(), items)
}

/// `concatenate`/`stack`/`vstack`/`hstack`/`dstack`/`column_stack` of a sequence of arrays.
#[pyfunction]
#[pyo3(signature = (seq, mode, axis=None, out=None))]
pub fn _join(
    py: Python<'_>,
    seq: &Obj<'_>,
    mode: &str,
    axis: Option<isize>,
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Py<PyAny>> {
    let all = arrays(seq)?;
    let refs: Vec<&Array> = all.iter().collect();
    let mode = match mode {
        "concatenate" => JoinMode::Concatenate(axis),
        "stack" => JoinMode::Stack(axis.unwrap_or(0)),
        "vstack" => JoinMode::Vstack,
        "hstack" => JoinMode::Hstack,
        "dstack" => JoinMode::Dstack,
        _ => JoinMode::ColumnStack,
    };
    if refs.is_empty() {
        return Err(PyValueError::new_err(
            "need at least one array to concatenate",
        ));
    }
    let r = guard(py, "concatenate", || numers::shape::join(&refs, mode))?;
    if let Some(o) = &out {
        let dst = o.borrow().inner.clone();
        guard(py, "concatenate", || numers::ufunc::assign(&dst, &r))?;
    }
    result(py, r, out)
}

/// `split`/`array_split`: `sections` an int (equal parts unless `uneven`) or split indices.
#[pyfunction]
pub fn _split<'py>(
    a: &Obj<'py>,
    sections: &Obj<'py>,
    axis: isize,
    uneven: bool,
) -> PyResult<Bound<'py, PyList>> {
    let p = arr(a)?;
    let x = p.borrow().inner.clone();
    let parts = match sections.extract::<usize>() {
        Ok(n) => guard(a.py(), "split", || {
            numers::shape::split_sections(&x, n, axis, !uneven)
        })
        .map_err(|e| {
            if e.is_instance_of::<PyValueError>(a.py()) && !uneven {
                PyValueError::new_err("array split does not result in an equal division")
            } else {
                e
            }
        })?,
        Err(_) => {
            let idx = ints(sections)?;
            guard(a.py(), "split", || {
                numers::shape::split_indices(&x, &idx, axis)
            })?
        }
    };
    views(&p, parts)
}

#[pyfunction]
#[pyo3(signature = (x, *, axis=0))]
pub fn unstack<'py>(x: &Obj<'py>, axis: isize) -> PyResult<Bound<'py, PyTuple>> {
    let p = arr(x)?;
    let a = p.borrow().inner.clone();
    let parts = guard(x.py(), "unstack", || numers::shape::unstack(&a, axis))?;
    PyTuple::new(x.py(), views(&p, parts)?)
}

#[pyfunction]
pub fn expand_dims(a: &Obj<'_>, axis: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let p = arr(a)?;
    let (x, axes) = (p.borrow().inner.clone(), ints(axis)?);
    view(&p, guard(a.py(), "expand_dims", || x.expand_dims(&axes))?)
}

#[pyfunction]
pub fn moveaxis(a: &Obj<'_>, source: &Obj<'_>, destination: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let p = arr(a)?;
    let (x, s, d) = (p.borrow().inner.clone(), ints(source)?, ints(destination)?);
    view(&p, guard(a.py(), "moveaxis", || x.moveaxis(&s, &d))?)
}

#[pyfunction]
#[pyo3(signature = (a, axis, start=0))]
pub fn rollaxis(a: &Obj<'_>, axis: isize, start: isize) -> PyResult<Py<PyAny>> {
    let p = arr(a)?;
    let x = p.borrow().inner.clone();
    view(&p, guard(a.py(), "rollaxis", || x.rollaxis(axis, start))?)
}

#[pyfunction]
#[pyo3(signature = (m, axis=None))]
pub fn flip(m: &Obj<'_>, axis: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let p = arr(m)?;
    let (x, axes) = (p.borrow().inner.clone(), axes_of(axis)?);
    view(&p, guard(m.py(), "flip", || x.flip(axes.as_deref()))?)
}

#[pyfunction]
#[pyo3(signature = (m, k=1, axes=(0, 1)))]
pub fn rot90(m: &Obj<'_>, k: isize, axes: (isize, isize)) -> PyResult<Py<PyAny>> {
    let p = arr(m)?;
    let x = p.borrow().inner.clone();
    view(&p, guard(m.py(), "rot90", || x.rot90(k, axes))?)
}

/// A read-only view of `array` broadcast to `shape`.
#[pyfunction]
pub fn broadcast_to(array: &Obj<'_>, shape: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let p = arr(array)?;
    let (x, shape) = (p.borrow().inner.clone(), sizes(shape)?);
    let mut r = guard(array.py(), "broadcast_to", || x.broadcast_to(&shape))?;
    r.set_read_only();
    view(&p, r)
}

/// The shape that `shapes` (ints or sequences of ints) broadcast to.
#[pyfunction]
#[pyo3(signature = (*args))]
pub fn broadcast_shapes<'py>(args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyTuple>> {
    let shapes = args
        .iter()
        .map(|s| sizes(&s))
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    if let Some(e) = broadcast_error(&refs) {
        return Err(e);
    }
    let out = guard(args.py(), "broadcast_shapes", || {
        numers::broadcast_many(&refs)
    })?;
    PyTuple::new(args.py(), out.as_slice())
}

/// The arrays and empty lists in nested lists, checked as `numpy.block` does: lists only, all
/// equally deep. Gives the position of the first innermost item (`None`: an empty list).
fn block_leaves(
    obj: &Obj<'_>,
    at: &mut Vec<Option<usize>>,
    leaves: &mut Vec<Array>,
) -> PyResult<Vec<Option<usize>>> {
    if obj.is_instance_of::<PyTuple>() {
        return Err(PyTypeError::new_err(format!(
            "{} is a tuple. Only lists can be used to arrange blocks, and np.block does not allow \
             implicit conversion from tuple to ndarray.",
            block_name(at)
        )));
    }
    let Ok(list) = obj.cast::<PyList>() else {
        leaves.push(to_array(obj, None)?.0);
        return Ok(at.clone());
    };
    let mut first: Option<Vec<Option<usize>>> = None;
    for (i, item) in list.iter().enumerate() {
        at.push(Some(i));
        let found = block_leaves(&item, at, leaves)?;
        at.pop();
        match &first {
            Some(f) if f.len() != found.len() => {
                return Err(PyValueError::new_err(format!(
                    "List depths are mismatched. First element was at depth {}, but there is an \
                     element at depth {} ({})",
                    f.len(),
                    found.len(),
                    block_name(&found)
                )));
            }
            Some(_) if !matches!(found.last(), Some(None)) => {}
            _ => first = Some(found),
        }
    }
    Ok(first.unwrap_or_else(|| at.iter().copied().chain([None]).collect()))
}

fn block_name(at: &[Option<usize>]) -> String {
    let index: String = at.iter().flatten().map(|i| format!("[{i}]")).collect();
    format!("arrays{index}")
}

fn block_tree<'a>(obj: &Obj<'_>, leaves: &mut std::slice::Iter<'a, Array>) -> Block<'a> {
    match obj.cast::<PyList>() {
        Ok(list) => Block::List(list.iter().map(|x| block_tree(&x, leaves)).collect()),
        Err(_) => Block::Array(leaves.next().expect("one array per leaf")),
    }
}

/// An array put together from nested lists of blocks.
#[pyfunction]
pub fn block(arrays: &Obj<'_>) -> PyResult<Py<PyArray>> {
    let mut leaves = Vec::new();
    let first = block_leaves(arrays, &mut Vec::new(), &mut leaves)?;
    if let Some(None) = first.last() {
        return Err(PyValueError::new_err(format!(
            "List at {} cannot be empty",
            block_name(&first)
        )));
    }
    let tree = block_tree(arrays, &mut leaves.iter());
    let r = guard(arrays.py(), "block", || numers::shape::block(&tree))?;
    Py::new(arrays.py(), PyArray::new(r))
}

#[pyfunction]
#[pyo3(signature = (*args))]
pub fn broadcast_arrays<'py>(args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyTuple>> {
    let py = args.py();
    let parents = args.iter().map(|a| arr(&a)).collect::<PyResult<Vec<_>>>()?;
    let all: Vec<Array> = parents.iter().map(|p| p.borrow().inner.clone()).collect();
    let shapes: Vec<&[usize]> = all.iter().map(Array::shape).collect();
    if let Some(e) = broadcast_error(&shapes) {
        return Err(e);
    }
    let refs: Vec<&Array> = all.iter().collect();
    let out = guard(py, "broadcast_arrays", || {
        numers::shape::broadcast_arrays(&refs)
    })?;
    let items = parents
        .iter()
        .zip(out)
        .map(|(p, a)| view(p, a))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, items)
}

#[pyfunction]
#[pyo3(signature = (a, shift, axis=None))]
pub fn roll(a: &Obj<'_>, shift: &Obj<'_>, axis: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let (x, shift, axes) = (to_array(a, None)?.0, ints(shift)?, axes_of(axis)?);
    let r = guard(a.py(), "roll", || x.roll(&shift, axes.as_deref()))?;
    result(a.py(), r, None)
}

#[pyfunction]
#[pyo3(name = "tile")]
pub fn tile(a: &Obj<'_>, reps: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let (x, reps) = (to_array(a, None)?.0, sizes(reps)?);
    let r = guard(a.py(), "tile", || x.tile(&reps))?;
    result(a.py(), r, None)
}

/// `atleast_1d/2d/3d` of one array (a view, as in NumPy).
#[pyfunction]
pub fn _atleast(a: &Obj<'_>, n: usize) -> PyResult<Py<PyAny>> {
    let p = arr(a)?;
    let x = p.borrow().inner.clone();
    let r = guard(a.py(), "atleast_nd", || match n {
        1 => numers::shape::atleast_1d(&x),
        2 => numers::shape::atleast_2d(&x),
        _ => numers::shape::atleast_3d(&x),
    })?;
    if r.shares_storage(&x) {
        view(&p, r)
    } else {
        result(a.py(), r, None)
    }
}

#[pyfunction]
#[pyo3(signature = (arr, values, axis=None))]
pub fn append(arr: &Obj<'_>, values: &Obj<'_>, axis: Option<isize>) -> PyResult<Py<PyAny>> {
    let (a, v) = (to_array(arr, None)?.0, to_array(values, None)?.0);
    let r = guard(arr.py(), "append", || numers::manip::append(&a, &v, axis))?;
    result(arr.py(), r, None)
}

#[pyfunction]
#[pyo3(signature = (arr, obj, axis=None))]
pub fn delete(arr: &Obj<'_>, obj: &Obj<'_>, axis: Option<isize>) -> PyResult<Py<PyAny>> {
    let a = to_array(arr, None)?.0;
    let len = match axis {
        Some(ax) => {
            let nd = a.ndim() as isize;
            let ax = if ax < 0 { ax + nd } else { ax };
            *a.shape().get(ax as usize).unwrap_or(&0) as isize
        }
        None => a.len() as isize,
    };
    let drop = index_list(obj, len)?;
    let r = guard(arr.py(), "delete", || {
        numers::manip::delete(&a, &drop, axis)
    })?;
    result(arr.py(), r, None)
}

/// Positions (`int`, sequence or `slice`) against an axis of `len`, negatives counted from the end.
fn index_list(obj: &Obj<'_>, len: isize) -> PyResult<Vec<usize>> {
    let raw: Vec<isize> = if let Ok(s) = obj.cast::<pyo3::types::PySlice>() {
        let i = s.indices(len)?;
        (0..i.slicelength)
            .map(|k| i.start + k as isize * i.step)
            .collect()
    } else {
        to_array(obj, None)?
            .0
            .astype(numers::INTP)
            .map_err(|e| crate::error::to_py(obj.py(), e, "index"))?
            .to_vec::<i64>()
            .unwrap_or_default()
            .into_iter()
            .map(|v| v as isize)
            .collect()
    };
    raw.into_iter()
        .map(|i| {
            let j = if i < 0 { i + len } else { i };
            usize::try_from(j)
                .ok()
                .filter(|&j| j as isize <= len)
                .ok_or_else(|| {
                    pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {i} is out of bounds for axis 0 with size {len}"
                    ))
                })
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (arr, obj, values, axis=None))]
pub fn insert(
    arr: &Obj<'_>,
    obj: &Obj<'_>,
    values: &Obj<'_>,
    axis: Option<isize>,
) -> PyResult<Py<PyAny>> {
    let a = to_array(arr, None)?.0;
    let v = to_array(values, Some(a.dtype()))?.0;
    let len = match axis {
        Some(ax) => {
            let nd = a.ndim() as isize;
            let ax = if ax < 0 { ax + nd } else { ax };
            *a.shape().get(ax as usize).unwrap_or(&0) as isize
        }
        None => a.len() as isize,
    };
    let one = obj.extract::<isize>().is_ok();
    let at = index_list(obj, len)?;
    let r = guard(arr.py(), "insert", || {
        numers::manip::insert(&a, &at, one, &v, axis)
    })?;
    result(arr.py(), r, None)
}

#[pyfunction]
pub fn resize(a: &Obj<'_>, new_shape: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let (x, shape) = (to_array(a, None)?.0, sizes(new_shape)?);
    let r = guard(a.py(), "resize", || numers::manip::resize(&x, &shape))?;
    result(a.py(), r, None)
}

#[pyfunction]
#[pyo3(signature = (filt, trim="fb"))]
pub fn trim_zeros(filt: &Obj<'_>, trim: &str) -> PyResult<Py<PyAny>> {
    let x = to_array(filt, None)?.0;
    let t = trim.to_ascii_lowercase();
    let axes: Vec<usize> = (0..x.ndim()).collect();
    let r = guard(filt.py(), "trim_zeros", || {
        numers::manip::trim_zeros(&x, &axes, t.contains('f'), t.contains('b'))
    })?;
    result(filt.py(), r, None)
}

/// `where(condition, x, y)`; the one-argument form is `nonzero` (in Python).
#[pyfunction]
pub fn _where(condition: &Obj<'_>, x: &Obj<'_>, y: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let py = condition.py();
    let cond = to_array(condition, None)?.0;
    let op = |o: &Obj<'_>| {
        Operand::of(o)?.ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("unsupported operand"))
    };
    let (x, y) = (op(x)?, op(y)?);
    let r = guard(py, "where", || {
        cond.where_select(x.input(None), y.input(None))
    })?;
    result(py, r, None)
}
