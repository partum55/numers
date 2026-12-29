//! Shape and manipulation functions (`concatenate`, `split`, `flip`, `roll`, `where`, ...): each
//! converts its arguments and calls one core function.
#![forbid(unsafe_code)]

use pyo3::exceptions::{
    PyIndexError, PyOverflowError, PyRecursionError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyFloat, PyInt, PyList, PyTuple, PyType};

use numers::shape::{Block, JoinMode};
use numers::{Array, Casting, DType, Error};

use crate::array::{PyArray, axes_of, kept, result};
use crate::convert::{c_axis, check_len, sized, to_array, to_array_kept};
use crate::dtype::{PyDType, shaped_dtype};
use crate::error::{
    broadcast_error, cast_error, check_imaginary, deprecated, guard, guard_view, run_sized,
};
use crate::ffi::shared_mut;
use crate::methods::dtype_opt;
use crate::scalar::Operand;

type Obj<'py> = Bound<'py, PyAny>;

/// `obj` as a `numers.Array` object (itself if it is one), so views can keep it as `base`.
pub fn arr<'py>(obj: &Obj<'py>) -> PyResult<Bound<'py, PyArray>> {
    Ok(
        crate::convert::_asarray(obj, None, None, None, 0, numers::MAX_NDIM as isize, true)?
            .cast_into()?,
    )
}

fn view(parent: &Bound<'_, PyArray>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(PyArray::wrap_view(parent, a)?.into_any())
}

/// A view that drops the subclass of `parent`, as NumPy's broadcasting functions do.
fn plain_view(parent: &Bound<'_, PyArray>, a: Array) -> PyResult<Py<PyAny>> {
    Ok(Py::new(parent.py(), PyArray::derived(parent, a))?.into_any())
}

fn arrays(seq: &Obj<'_>) -> PyResult<Vec<Array>> {
    check_len(seq)?;
    if let Ok(t) = seq.cast::<PyTuple>() {
        return t.iter().map(|x| to_array(&x, None).map(|a| a.0)).collect();
    }
    seq.try_iter()?
        .map(|x| to_array(&x?, None).map(|a| a.0))
        .collect()
}

fn ints(obj: &Obj<'_>) -> PyResult<Vec<isize>> {
    // A tuple first: a failed `extract::<isize>` makes an exception, which costs more than the rest.
    if let Ok(t) = obj.cast::<PyTuple>() {
        return t.iter().map(|n| n.extract()).collect();
    }
    obj.extract::<isize>()
        .map(|i| vec![i])
        .or_else(|_| sized(obj))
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

/// NumPy's text for arrays that cannot be joined along `axis` (`None`: stacked along a new one).
fn join_mismatch(shapes: &[Vec<usize>], axis: Option<usize>) -> PyErr {
    let Some(axis) = axis else {
        return PyValueError::new_err("all input arrays must have the same shape");
    };
    let first = &shapes[0];
    for (i, s) in shapes.iter().enumerate() {
        if s.len() != first.len() {
            return PyValueError::new_err(format!(
                "all the input arrays must have same number of dimensions, but the array at index \
                 0 has {} dimension(s) and the array at index {i} has {} dimension(s)",
                first.len(),
                s.len()
            ));
        }
        if let Some(d) = (0..s.len()).find(|&d| d != axis && s[d] != first[d]) {
            return PyValueError::new_err(format!(
                "all the input array dimensions except for the concatenation axis must match \
                 exactly, but along dimension {d}, the array at index 0 has size {} and the array \
                 at index {i} has size {}",
                first[d], s[d]
            ));
        }
    }
    PyValueError::new_err("the arrays cannot be joined")
}

/// The array among the arguments of a call, positional then by name, from `first` up to `last`,
/// whose class the result takes: an instance of `matrix` or of a class that a program derived from
/// `Array`. As in NumPy it has the highest `__array_priority__`, and the first one wins a tie; a
/// plain array has 0 and wins none. If the function `joins`, also one in a list or tuple there, and only a
/// priority above 0 counts. Nearly always there is none.
#[pyfunction]
pub fn _holder<'py>(
    matrix: &Bound<'py, PyType>,
    args: &Bound<'py, PyTuple>,
    kwargs: &Bound<'py, PyDict>,
    first: usize,
    last: usize,
    joins: bool,
) -> PyResult<Option<Obj<'py>>> {
    let mut best: (f64, Option<Obj<'py>>) = (if joins { 0.0 } else { f64::NEG_INFINITY }, None);
    let mut look = |a: Obj<'py>| -> PyResult<()> {
        if a.is_exact_instance_of::<PyArray>() {
            if best.0 < 0.0 {
                best = (0.0, None);
            }
        } else if a.is_instance_of::<PyArray>()
            && (a.is_instance(matrix)? || crate::array::derived_class(&a))
        {
            let priority = a.getattr("__array_priority__")?.extract::<f64>()?;
            if priority > best.0 || !joins && best.1.is_none() && priority == best.0 {
                best = (priority, Some(a));
            }
        }
        Ok(())
    };
    let named = kwargs.iter().map(|(_, a)| a);
    for a in args.iter().chain(named).take(last).skip(first) {
        if joins && let Ok(t) = a.cast_exact::<PyTuple>() {
            t.iter().try_for_each(&mut look)?;
        } else if joins && let Ok(l) = a.cast_exact::<PyList>() {
            l.iter().try_for_each(&mut look)?;
        } else {
            look(a)?;
        }
    }
    Ok(best.1)
}

/// Whether `x` is a Python number, which gives way to other dtypes.
fn python_number(x: &Obj<'_>) -> bool {
    x.is_exact_instance_of::<PyFloat>()
        || x.is_exact_instance_of::<PyInt>()
        || x.is_exact_instance_of::<PyComplex>()
}

/// The common dtype of the items of `seq` if Python numbers, which only count for their kind,
/// stand next to others.
fn weak_dtype(py: Python<'_>, seq: &Obj<'_>) -> PyResult<Option<DType>> {
    let items = seq.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let weak = items.iter().filter(|x| python_number(x)).count();
    if weak == 0 || weak == items.len() {
        return Ok(None);
    }
    let args = items.into_iter().map(|x| match python_number(&x) {
        true => Ok(x),
        false => Ok(PyArray::new(to_array(&x, None)?.0)
            .into_pyobject(py)?
            .into_any()),
    });
    let d = crate::misc::result_type(py, args.collect::<PyResult<_>>()?)?;
    Ok(Some(d.get().0))
}

/// [`weak_dtype`] for `choose`.
#[pyfunction]
pub fn _weak_dtype(py: Python<'_>, seq: &Obj<'_>) -> PyResult<Option<PyDType>> {
    Ok(weak_dtype(py, seq)?.map(PyDType::from))
}

/// `concatenate`/`stack`/`vstack`/`hstack`/`dstack`/`column_stack` of a sequence of arrays.
#[pyfunction]
#[pyo3(signature = (seq, mode, axis=None, out=None, dtype=None, casting="same_kind"))]
pub fn _join(
    py: Python<'_>,
    seq: &Obj<'_>,
    mode: &str,
    axis: Option<&Obj<'_>>,
    out: Option<&Obj<'_>>,
    dtype: Option<&Obj<'_>>,
    casting: &str,
) -> PyResult<Py<PyAny>> {
    let axis = match axis {
        None => None,
        Some(a) if mode == "concatenate" => c_axis(a)?,
        Some(a) => a.extract()?,
    };
    let usual = seq.is_instance_of::<PyTuple>() || seq.is_instance_of::<PyList>();
    if !usual && !seq.hasattr("__getitem__")? {
        return Err(PyTypeError::new_err(match mode {
            "concatenate" => "The first input argument needs to be a sequence",
            _ => "arrays to stack must be passed as a \"sequence\" type such as list or tuple.",
        }));
    }
    let mut all = arrays(seq)?;
    if let Some(d) = dtype.filter(|d| !d.is_none())
        && !shaped_dtype(d, false)?.1.is_empty()
    {
        return Err(PyTypeError::new_err(format!(
            "The dtype `{}` is not a valid dtype for concatenation since it is a subarray dtype.",
            d.repr()?
        )));
    }
    let mut dtype = dtype_opt(dtype)?;
    // Along no axis scalars may stand among the arrays, and Python's give way to the others.
    if axis.is_none() && mode == "concatenate" && dtype.is_none() {
        let weak = weak_dtype(py, seq)?;
        if out.is_none_or(|o| o.is_none()) {
            dtype = weak;
        }
        if let Some(d) = weak {
            for (x, a) in seq.try_iter()?.zip(&mut all) {
                let x = x?;
                if python_number(&x) {
                    *a = to_array(&x, Some(d))?.0;
                }
            }
        }
    }
    // A Python int has to fit the dtype asked for, whatever a cast would wrap it to.
    if let Some(d) = dtype.filter(|d| d.is_integer())
        && axis.is_none()
        && mode == "concatenate"
        && !matches!(casting, "no" | "equiv")
    {
        for x in seq.try_iter()? {
            let x = x?;
            if x.is_exact_instance_of::<pyo3::types::PyInt>() {
                to_array(&x, Some(d))?;
            }
        }
    }
    let refs: Vec<&Array> = all.iter().collect();
    let out = out
        .filter(|o| !o.is_none())
        .map(|o| o.cast::<PyArray>().cloned())
        .transpose()
        .map_err(|_| PyTypeError::new_err("'out' must be an array"))?;
    let rule = Casting::parse(casting).map_err(|_| {
        PyValueError::new_err(format!(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe' (got '{casting}')"
        ))
    })?;
    let mode = match mode {
        "concatenate" => JoinMode::Concatenate(axis),
        "stack" => JoinMode::Stack(axis.unwrap_or(0)),
        "vstack" => JoinMode::Vstack,
        "hstack" => JoinMode::Hstack,
        "dstack" => JoinMode::Dstack,
        _ => JoinMode::ColumnStack,
    };
    if refs.is_empty() {
        let what = if matches!(mode, JoinMode::Stack(_)) {
            "stack"
        } else {
            "concatenate"
        };
        return Err(PyValueError::new_err(format!(
            "need at least one array to {what}"
        )));
    }
    if dtype.is_some() && out.is_some() {
        return Err(PyTypeError::new_err(
            "concatenate() only takes `out` or `dtype` as an argument, but both were provided.",
        ));
    }
    let o = out.as_ref().map(|o| o.borrow().inner.clone());
    if let Some(to) = dtype.or(o.as_ref().map(Array::dtype))
        && let Some(a) = all.iter().find(|a| !numers::can_cast(a.dtype(), to, rule))
    {
        return Err(cast_error(a.dtype(), to, casting));
    }
    if let Some(to) = dtype.or(o.as_ref().map(Array::dtype))
        && let Some(a) = all
            .iter()
            .find(|a| numers::discards_imaginary(a.dtype(), to))
    {
        check_imaginary(py, a.dtype(), to)?;
    }
    let work = all.iter().map(Array::len).sum();
    let joined = run_sized(py, "concatenate", work, || {
        numers::reporting_casts("cast", || {
            numers::shape::join_with(&refs, mode, dtype, o.as_ref().map(shared_mut), rule)
        })
    })?;
    let r = joined.map_err(|e| {
        let shapes = |least: usize| -> Vec<Vec<usize>> {
            let pad = |a: &Array| {
                let lead = least.saturating_sub(a.ndim());
                std::iter::repeat_n(1, lead)
                    .chain(a.shape().iter().copied())
                    .collect()
            };
            all.iter().map(pad).collect()
        };
        match (e, mode) {
            (Error::LengthMismatch { .. }, _) if out.is_some() => {
                PyValueError::new_err("Output array is the wrong shape")
            }
            (Error::ShapeMismatch, JoinMode::Stack(_)) => join_mismatch(&shapes(0), None),
            (Error::ShapeMismatch, JoinMode::Vstack) => join_mismatch(&shapes(2), Some(0)),
            (Error::ShapeMismatch, JoinMode::Hstack) => {
                let s = shapes(1);
                let axis = usize::from(s[0].len() > 1);
                join_mismatch(&s, Some(axis))
            }
            (Error::ShapeMismatch, JoinMode::Concatenate(Some(ax))) => {
                let nd = all[0].ndim();
                join_mismatch(
                    &shapes(0),
                    Some(if ax < 0 { ax + nd as isize } else { ax } as usize),
                )
            }
            (Error::InvalidValue, _) => {
                PyValueError::new_err("zero-dimensional arrays cannot be concatenated")
            }
            (e, _) => crate::error::to_py(py, e, "concatenate"),
        }
    })?;
    match out {
        Some(_) => result(py, r, out),
        None => Ok(Py::new(py, PyArray::new(r))?.into_any()),
    }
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

/// The array split into a tuple of arrays along an axis.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.unstack.html
#[pyfunction]
#[pyo3(signature = (x, *, axis=0))]
pub fn unstack<'py>(x: &Obj<'py>, axis: isize) -> PyResult<Bound<'py, PyTuple>> {
    let p = arr(x)?;
    let a = p.borrow().inner.clone();
    let parts = guard(x.py(), "unstack", || numers::shape::unstack(&a, axis))?;
    PyTuple::new(x.py(), views(&p, parts)?)
}

/// The array with new axes of length one inserted.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html
#[pyfunction]
pub fn expand_dims(a: &Obj<'_>, axis: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let p = arr(a)?;
    let (x, axes) = (p.borrow().inner.clone(), ints(axis)?);
    view(&p, guard(a.py(), "expand_dims", || x.expand_dims(&axes))?)
}

/// Checks `axes`, the argument `name`, with its name in the messages.
fn check_axes(py: Python<'_>, axes: &[isize], ndim: usize, name: &str) -> PyResult<()> {
    match numers::normalize_axes(axes, ndim) {
        Ok(_) => Ok(()),
        Err(Error::AxisOutOfRange { .. }) => {
            let nd = ndim as isize;
            let bad = axes.iter().find(|&&a| a < -nd || a >= nd).unwrap_or(&0);
            Err(crate::error::numers_error(
                py,
                "exceptions",
                "AxisError",
                format!("{name}: axis {bad} is out of bounds for array of dimension {ndim}"),
            ))
        }
        Err(Error::InvalidValue) => Err(PyValueError::new_err(format!(
            "repeated axis in `{name}` argument"
        ))),
        Err(e) => Err(crate::error::to_py(py, e, name)),
    }
}

/// The array with axes moved to new positions.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.moveaxis.html
#[pyfunction]
pub fn moveaxis(a: &Obj<'_>, source: &Obj<'_>, destination: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let p = arr(a)?;
    let (x, s, d) = (p.borrow().inner.clone(), ints(source)?, ints(destination)?);
    check_axes(a.py(), &s, x.ndim(), "source")?;
    check_axes(a.py(), &d, x.ndim(), "destination")?;
    if s.len() != d.len() {
        return Err(PyValueError::new_err(
            "`source` and `destination` arguments must have the same number of elements",
        ));
    }
    view(&p, guard(a.py(), "moveaxis", || x.moveaxis(&s, &d))?)
}

/// The array with an axis rolled backwards to a position.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.rollaxis.html
#[pyfunction]
#[pyo3(signature = (a, axis, start=0))]
pub fn rollaxis(a: &Obj<'_>, axis: isize, start: isize) -> PyResult<Py<PyAny>> {
    let p = arr(a)?;
    let x = p.borrow().inner.clone();
    view(&p, guard(a.py(), "rollaxis", || x.rollaxis(axis, start))?)
}

/// The array with the order of elements reversed along the given axes.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.flip.html
#[pyfunction]
#[pyo3(signature = (m, axis=None))]
pub fn flip(m: &Obj<'_>, axis: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let p = arr(m)?;
    let (x, axes) = (p.borrow().inner.clone(), axes_of(axis)?);
    // A view: no work to time or errors to look for.
    view(&p, guard_view(m.py(), "flip", || x.flip(axes.as_deref()))?)
}

/// The `k` of `rot90`: NumPy still takes a float, with a warning.
pub struct Turns(isize);

impl<'a, 'py> FromPyObject<'a, 'py> for Turns {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let py = obj.py();
        let index = py.import("operator")?.call_method1("index", (&*obj,));
        let k = match index {
            Ok(k) => k,
            Err(_) => {
                deprecated(
                    py,
                    &format!(
                        "Passing a value for k ({}) that is not an integer type has been \
                         deprecated in NumPy 2.5. The value will be cast to an integer.  In the \
                         future this will be an error.",
                        crate::error::repr(&obj)
                    ),
                )?;
                // Python's `int` refuses NaN and infinity.
                py.import("builtins")?.getattr("int")?.call1((&*obj,))?
            }
        };
        // `k` may be any size: only what is left of whole turns matters.
        Ok(Turns(k.call_method1("__mod__", (4,))?.extract()?))
    }
}

/// The array rotated by 90 degrees in a plane.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.rot90.html
#[pyfunction]
#[pyo3(
    signature = (m, k=Turns(1), axes=vec![0, 1]),
    text_signature = "(m, k=1, axes=(0, 1))"
)]
pub fn rot90(
    m: &Obj<'_>,
    k: Turns,
    #[pyo3(from_py_with = sized)] axes: Vec<isize>,
) -> PyResult<Py<PyAny>> {
    let k = k.0;
    let p = arr(m)?;
    let x = p.borrow().inner.clone();
    let [a0, a1] = axes[..] else {
        return Err(PyValueError::new_err("len(axes) must be 2."));
    };
    let nd = x.ndim() as isize;
    if a0 != a1 && [a0, a1].iter().any(|&a| a < -nd || a >= nd) {
        return Err(PyValueError::new_err(format!(
            "Axes=({a0}, {a1}) out of range for array of ndim={nd}."
        )));
    }
    let axes = (a0, a1);
    view(&p, guard(m.py(), "rot90", || x.rot90(k, axes))?)
}

/// `r`, made from `p`, as an array of the class of `p` if `subok`.
fn of_class(p: &Bound<'_, PyArray>, r: Array, subok: bool) -> PyResult<Py<PyAny>> {
    match subok {
        true => view(p, r),
        false => plain_view(p, r),
    }
}

/// A read-only view of `array` broadcast to `shape`.
#[pyfunction]
#[pyo3(signature = (array, shape, subok=false))]
pub fn broadcast_to(array: &Obj<'_>, shape: &Obj<'_>, subok: bool) -> PyResult<Py<PyAny>> {
    let p = arr(array)?;
    if !shape.is_instance_of::<pyo3::types::PyInt>() {
        crate::convert::whole_list::<isize>(shape)?; // which refuses a bool
    }
    let (x, shape) = (p.borrow().inner.clone(), sizes(shape)?);
    let mut r = guard(array.py(), "broadcast_to", || x.broadcast_to(&shape))?;
    r.set_read_only();
    of_class(&p, r, subok)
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
    let out = guard_view(args.py(), "broadcast_shapes", || {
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
    if at.len() >= numers::MAX_NDIM {
        return Err(PyRecursionError::new_err(
            "maximum recursion depth exceeded in np.block: a list may hold itself",
        ));
    }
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

/// The arrays broadcast against each other, as views.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.broadcast_arrays.html
#[pyfunction]
#[pyo3(signature = (*args, subok=false))]
pub fn broadcast_arrays<'py>(
    args: &Bound<'py, PyTuple>,
    subok: bool,
) -> PyResult<Bound<'py, PyTuple>> {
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
        .map(|(p, a)| of_class(p, a, subok))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, items)
}

/// The elements rolled along an axis.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.roll.html
#[pyfunction]
#[pyo3(signature = (a, shift, axis=None))]
pub fn roll(a: &Obj<'_>, shift: &Obj<'_>, axis: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let (x, axes) = (to_array_kept(a, None)?.0, axes_of(axis)?);
    let shift = match ints(shift) {
        Ok(s) => s,
        // An integer past `isize` shifts by its remainder; any length divides that of the array.
        Err(_) if shift.is_instance_of::<PyInt>() => {
            vec![
                shift
                    .call_method1("__mod__", (x.len().max(1),))?
                    .extract()?,
            ]
        }
        Err(e) => return Err(e),
    };
    let r = guard(a.py(), "roll", || x.roll(&shift, axes.as_deref()))?;
    result(a.py(), r, None)
}

/// The array repeated the given number of times along each axis.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.tile.html
#[pyfunction]
#[pyo3(name = "tile")]
pub fn tile(a: &Obj<'_>, reps: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let (x, reps) = (to_array_kept(a, None)?.0, ints(reps)?);
    if reps.iter().any(|&n| n < 0) {
        return Err(PyValueError::new_err(
            "repeats may not contain negative values",
        ));
    }
    let reps: Vec<usize> = reps.into_iter().map(|n| n as usize).collect();
    let r = guard(a.py(), "tile", || x.tile(&reps))?;
    result(a.py(), r, None)
}

/// `atleast_1d/2d/3d` of one array (a view, as in NumPy).
#[pyfunction]
pub fn _atleast(a: &Obj<'_>, n: usize) -> PyResult<Py<PyAny>> {
    let p = arr(a)?;
    let x = p.borrow().inner.clone();
    let r = guard_view(a.py(), "atleast_nd", || match n {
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

/// The array with values appended at the end, along an axis.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.append.html
#[pyfunction]
#[pyo3(signature = (arr, values, axis=None))]
pub fn append(arr: &Obj<'_>, values: &Obj<'_>, axis: Option<isize>) -> PyResult<Py<PyAny>> {
    let (a, v) = (to_array(arr, None)?.0, to_array(values, None)?.0);
    let r =
        guard(arr.py(), "append", || numers::manip::append(&a, &v, axis)).map_err(
            |e| match axis {
                Some(ax)
                    if e.is_instance_of::<PyValueError>(arr.py())
                        && (-1..a.ndim() as isize).contains(&ax) =>
                {
                    let at = ax.rem_euclid(a.ndim().max(1) as isize) as usize;
                    join_mismatch(&[a.shape().to_vec(), v.shape().to_vec()], Some(at))
                }
                _ => e,
            },
        )?;
    result(arr.py(), r, None)
}

/// The length of `axis` of `a` (its size for `None`), and the axis as NumPy's messages show it.
fn axis_len(py: Python<'_>, a: &Array, axis: Option<isize>) -> PyResult<(isize, isize)> {
    let Some(ax) = axis else {
        return Ok((a.len() as isize, 0));
    };
    let at = numers::resolve_axis(ax, a.ndim()).map_err(|e| crate::error::to_py(py, e, "axis"))?;
    Ok((a.shape()[at] as isize, at as isize))
}

/// The array with sub-arrays along an axis deleted.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.delete.html
#[pyfunction]
#[pyo3(signature = (arr, obj, axis=None))]
pub fn delete(arr: &Obj<'_>, obj: &Obj<'_>, axis: Option<isize>) -> PyResult<Py<PyAny>> {
    let a = to_array_kept(arr, None)?.0;
    let len = axis_len(arr.py(), &a, axis)?;
    let drop = index_list(obj, len, "delete")?.0;
    let r = guard(arr.py(), "delete", || {
        numers::manip::delete(&a, &drop, axis)
    })?;
    result(arr.py(), r, None)
}

/// Positions (`int`, sequence, mask or `slice`) against an axis of `len`, negatives counted from the
/// end, and whether they are a single number. `what` (`delete` or `insert`) is in the messages.
fn index_list(
    obj: &Obj<'_>,
    (len, axis): (isize, isize),
    what: &str,
) -> PyResult<(Vec<usize>, bool)> {
    let py = obj.py();
    let mut one = false;
    let raw: Vec<isize> = if let Ok(s) = obj.cast::<pyo3::types::PySlice>() {
        let i = s.indices(len)?;
        (0..i.slicelength)
            .map(|k| i.start + k as isize * i.step)
            .collect()
    } else {
        let mut at = to_array(obj, None)?.0;
        if at.dtype().is_bool() {
            if at.ndim() != 1 || (what == "delete" && at.len() as isize != len) {
                return Err(PyValueError::new_err(match what {
                    "delete" => format!(
                        "boolean array argument obj to delete must be one dimensional and match \
                         the axis length of {len}"
                    ),
                    _ => "boolean array argument obj to insert must be one dimensional".into(),
                }));
            }
            // The masked elements of a masked array are not true.
            at = match obj.cast::<PyArray>() {
                Ok(m) if !m.is_exact_instance_of::<PyArray>() => {
                    to_array(&m.call_method0("nonzero")?.get_item(0)?, None)?.0
                }
                _ => guard(py, what, || at.flatnonzero())?,
            };
        } else if at.is_empty() && !obj.is_instance_of::<PyArray>() {
            at = guard(py, what, || at.astype(numers::INTP))?; // `[]` is no float array here
        }
        if !at.dtype().is_integer() {
            return Err(PyIndexError::new_err(
                "arrays used as indices must be of integer (or boolean) type",
            ));
        }
        if what == "insert" && at.ndim() > 1 {
            return Err(PyValueError::new_err(
                "index array argument obj to insert must be one dimensional or scalar",
            ));
        }
        one = at.ndim() == 0;
        if at.dtype() == numers::DType::U64 {
            // Past int64 a position is out of bounds, whatever a cast would wrap it to.
            let mut raw = Vec::with_capacity(at.len());
            guard(py, what, || {
                at.for_each_scalar(|_, s| raw.push(s.to_i64().map_or(isize::MAX, |v| v as isize)))
            })?;
            raw
        } else {
            let at = guard(py, what, || {
                at.astype(numers::DType::I64)?.try_copy(numers::Order::C)
            })?;
            let ints = at.as_slice::<i64>().unwrap_or(&[]);
            ints.iter().map(|&v| v as isize).collect()
        }
    };
    let last = if what == "insert" { len } else { len - 1 };
    let at = raw.into_iter().map(|i| {
        let j = if i < 0 { i + len } else { i };
        usize::try_from(j)
            .ok()
            .filter(|&j| j as isize <= last)
            .ok_or_else(|| {
                PyIndexError::new_err(format!(
                    "index {i} is out of bounds for axis {axis} with size {len}"
                ))
            })
    });
    Ok((at.collect::<PyResult<_>>()?, one))
}

/// The array with values inserted before the given indices.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.insert.html
#[pyfunction]
#[pyo3(signature = (arr, obj, values, axis=None))]
pub fn insert(
    arr: &Obj<'_>,
    obj: &Obj<'_>,
    values: &Obj<'_>,
    axis: Option<isize>,
) -> PyResult<Py<PyAny>> {
    let a = to_array_kept(arr, None)?.0;
    let v = to_array(values, Some(a.dtype()))?.0;
    let len = axis_len(arr.py(), &a, axis)?;
    let (at, one) = index_list(obj, len, "insert")?;
    let r = guard(arr.py(), "insert", || {
        numers::manip::insert(&a, &at, one, &v, axis)
    })?;
    result(arr.py(), r, None)
}

/// A new array of the given shape, the input repeated to fill it.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.resize.html
#[pyfunction]
pub fn resize(a: &Obj<'_>, new_shape: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let (x, shape) = (to_array(a, None)?.0, sizes(new_shape)?);
    let r = guard(a.py(), "resize", || numers::manip::resize(&x, &shape))?;
    match a.cast::<PyArray>() {
        Ok(a) if x.is_empty() => kept(a, result(a.py(), r, None)?), // as NumPy, by `zeros_like`
        _ => result(a.py(), r, None),
    }
}

#[pyfunction]
#[pyo3(signature = (filt, trim="fb", axis=None))]
pub fn trim_zeros(filt: &Obj<'_>, trim: &str, axis: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
    let p = arr(filt)?;
    let x = p.borrow().inner.clone();
    let t = trim.to_lowercase();
    if !matches!(t.as_str(), "fb" | "bf" | "f" | "b") {
        return Err(PyValueError::new_err(format!(
            "unexpected character(s) in `trim`: '{trim}'"
        )));
    }
    let axes = match axes_of(axis)? {
        Some(axes) => {
            check_axes(filt.py(), &axes, x.ndim(), "axis")?;
            let norm = numers::normalize_axes(&axes, x.ndim());
            norm.map_err(|e| crate::error::to_py(filt.py(), e, "trim_zeros"))?
                .to_vec()
        }
        None => (0..x.ndim()).collect(),
    };
    if axes.is_empty() {
        return Ok(p.into_any().unbind());
    }
    let r = guard(filt.py(), "trim_zeros", || {
        numers::manip::trim_zeros(&x, &axes, t.contains('f'), t.contains('b'))
    })?;
    view(&p, r)
}

/// A Python `int` past `int64` as the value it has beside `other`.
fn beside(number: Operand, other: &Operand) -> PyResult<Operand> {
    let v = match number {
        Operand::Int(v) if i64::try_from(v).is_err() => v as f64,
        Operand::BigInt(v) => v,
        _ => return Ok(number),
    };
    let inexact = match other {
        Operand::Array(a) => a.dtype().is_float() || a.dtype().is_complex(),
        Operand::Scalar(s) => s.dtype().is_float() || s.dtype().is_complex(),
        Operand::Float(_) | Operand::Complex(_) => true,
        Operand::Int(_) | Operand::BigInt(_) => false,
    };
    match number.strong() {
        _ if inexact && v.is_infinite() => Err(PyOverflowError::new_err(
            "int too large to convert to float",
        )),
        _ if inexact => Ok(Operand::Float(v)),
        s @ Operand::Scalar(_) => Ok(s),
        _ => Err(crate::scalar::too_big()),
    }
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
    for (number, other) in [(&x, &y), (&y, &x)] {
        let dtype = match other {
            Operand::Array(a) => a.dtype(),
            Operand::Scalar(s) => s.dtype(),
            _ => continue,
        };
        if let Operand::Int(v) = *number
            && (dtype.is_integer() || matches!(dtype, numers::DType::Timedelta(_)))
            && !dtype.holds_int(v)
        {
            return Err(PyOverflowError::new_err(format!(
                "Python integer {v} out of bounds for {}",
                dtype.name()
            )));
        }
    }
    let (x, y) = (beside(x, &y)?, y);
    let y = beside(y, &x)?;
    let r = guard(py, "where", || {
        cond.where_select(x.input(None), y.input(None))
    })?;
    result(py, r, None)
}
