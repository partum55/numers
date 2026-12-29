//! `numers.nditer` and `numers.nested_iters`: the core iterator of [`numers::nditer`].
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PySlice, PyString, PyTuple};

use numers::index::IndexItem;
use numers::nditer::{self, IterOptions, NdIter, Nested, OpSpec, flag};
use numers::{Array, Casting, DType};

use crate::array::PyArray;
use crate::convert::{check_len, parse_order, sized, to_array_kept};
use crate::dtype::{PyDType, to_dtype};
use crate::error::{guard, to_py};

type Obj<'py> = Bound<'py, PyAny>;

/// The levels that the iterators of one `nested_iters` share; `nditer` has one.
#[pyclass]
struct Levels(Nested);

/// Iterates over the elements of several arrays broadcast together, in the order of their memory.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.html
#[pyclass(name = "nditer", module = "numers")]
pub struct PyNdIter {
    levels: Py<Levels>,
    level: usize,
    ops: Vec<Py<PyArray>>,
}

fn err(py: Python<'_>, e: numers::Error) -> PyErr {
    to_py(py, e, "nditer")
}

fn is_list(obj: &Obj<'_>) -> bool {
    obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>()
}

fn items<'py>(obj: &Obj<'py>) -> PyResult<Vec<Obj<'py>>> {
    check_len(obj)?;
    obj.try_iter()?.collect()
}

fn names(obj: &Obj<'_>, what: &str) -> PyResult<Vec<String>> {
    let bad = || PyValueError::new_err(format!("{what} must be a list or tuple of strings"));
    if !is_list(obj) {
        return Err(bad());
    }
    items(obj)?
        .iter()
        .map(|s| match s.extract::<Vec<u8>>() {
            Ok(b) if !s.is_instance_of::<PyString>() => String::from_utf8(b).map_err(|_| bad()),
            _ => s.extract().map_err(|_| bad()),
        })
        .collect()
}

/// `op_flags`: one list of names for each operand, or one for all of them.
fn per_op_flags(py: Python<'_>, obj: &Obj<'_>, nop: usize) -> PyResult<Vec<Option<u32>>> {
    let flags = |obj: &Obj<'_>| -> PyResult<u32> {
        nditer::op_flags(&names(obj, "op_flags")?).map_err(|e| err(py, e))
    };
    if !is_list(obj) {
        return Err(PyValueError::new_err(
            "op_flags must be a tuple or array of per-op flag-tuples",
        ));
    }
    let each = items(obj)?;
    if each.len() == nop && !each.iter().any(|f| f.is_instance_of::<PyString>()) {
        return each
            .iter()
            .map(|f| (!f.is_none()).then(|| flags(f)).transpose())
            .collect();
    }
    Ok(vec![Some(flags(obj)?); nop])
}

/// `op_dtypes`: a dtype (or None) for each operand, or one for all of them.
fn per_op_dtypes(obj: Option<&Obj<'_>>, nop: usize) -> PyResult<Vec<Option<DType>>> {
    let one = |d: &Obj<'_>| (!d.is_none()).then(|| to_dtype(d)).transpose();
    let Some(obj) = obj else {
        return Ok(vec![None; nop]);
    };
    if is_list(obj) && obj.len()? == nop {
        // A list that is no list of dtypes is one dtype, of records.
        if let Ok(all) = items(obj)?.iter().map(one).collect() {
            return Ok(all);
        }
    }
    Ok(vec![one(obj)?; nop])
}

fn axis_list(obj: &Obj<'_>) -> PyResult<Vec<isize>> {
    items(obj)?
        .iter()
        .map(|i| if i.is_none() { Ok(-1) } else { i.extract() })
        .collect()
}

/// The arguments that `nditer` and `nested_iters` share.
struct Args<'py> {
    objects: Vec<Obj<'py>>,
    specs: Vec<OpSpec>,
    options: IterOptions,
}

fn parse<'py>(
    op: &Obj<'py>,
    flags: Option<&Obj<'py>>,
    op_flags: Option<&Obj<'py>>,
    op_dtypes: Option<&Obj<'py>>,
    order: &str,
    casting: &str,
    buffersize: isize,
) -> PyResult<Args<'py>> {
    let py = op.py();
    let objects = if is_list(op) {
        items(op)?
    } else {
        vec![op.clone()]
    };
    let nop = objects.len();
    let flags = match flags {
        Some(f) => {
            nditer::global_flags(&names(f, "Iterator global flags")?).map_err(|e| err(py, e))?
        }
        None => 0,
    };
    let per_op = match op_flags {
        Some(f) => per_op_flags(py, f, nop)?,
        None => vec![None; nop],
    };
    let dtypes = per_op_dtypes(op_dtypes, nop)?;
    let mut specs = Vec::with_capacity(nop);
    for ((obj, own), dtype) in objects.iter().zip(per_op).zip(dtypes) {
        let (array, owner) = match obj.is_none() {
            true => (None, None),
            false => {
                let (array, owner) = to_array_kept(obj, None)?;
                (Some(array), Some(owner))
            }
        };
        let mut spec = OpSpec::new(array);
        spec.flags = own.unwrap_or(spec.flags);
        spec.dtype = dtype;
        if matches!(owner, Some(None)) && spec.flags & (flag::READWRITE | flag::WRITEONLY) != 0 {
            return Err(PyTypeError::new_err(
                "Iterator operand is flagged as writeable, but is an object which cannot be \
                 written back to via WRITEBACKIFCOPY",
            ));
        }
        specs.push(spec);
    }
    let casting = Casting::parse(casting).map_err(|_| {
        PyValueError::new_err(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind', or 'unsafe'",
        )
    })?;
    let buffersize = usize::try_from(buffersize)
        .map_err(|_| PyValueError::new_err("buffersize must be non-negative"))?;
    let options = IterOptions {
        flags,
        order: parse_order(Some(order))?,
        casting,
        shape: None,
        buffersize,
    };
    Ok(Args {
        objects,
        specs,
        options,
    })
}

/// The Python objects of the operands: those given, where the iterator uses them as they are.
/// The class of an array that the iterator allocates as operand `i`: that of the operand with the
/// highest `__array_priority__`. `None` for a plain array, or with the flag `no_subtype`.
fn subtype<'py>(
    given: &[Obj<'py>],
    op_flags: Option<&Obj<'py>>,
    i: usize,
) -> PyResult<Option<Obj<'py>>> {
    let mut best: Option<(f64, Obj<'py>)> = None;
    for o in given.iter().filter(|o| crate::ufunc::has_wrap(o)) {
        let priority = o.getattr("__array_priority__").and_then(|p| p.extract())?;
        if o.is_instance_of::<PyArray>() && best.as_ref().is_none_or(|b| priority > b.0) {
            best = Some((priority, o.get_type().into_any()));
        }
    }
    let Some((_, kind)) = best else {
        return Ok(None);
    };
    let flags = op_flags.map(|f| f.get_item(i)).transpose()?;
    let plain = flags.is_some_and(|f| f.contains("no_subtype").unwrap_or(false));
    Ok((!plain).then_some(kind))
}

fn operands(
    py: Python<'_>,
    it: &NdIter,
    given: &[Obj<'_>],
    op_flags: Option<&Obj<'_>>,
) -> PyResult<Vec<Py<PyArray>>> {
    (0..it.nop())
        .map(|i| {
            let used = it.operand(i);
            let same = |a: &Array| {
                a.shares_storage(used)
                    && a.as_ptr() == used.as_ptr()
                    && a.dtype() == used.dtype()
                    && a.shape() == used.shape()
                    && a.strides() == used.strides()
            };
            let obj = &given[i];
            if let Ok(a) = obj.cast::<PyArray>()
                && same(&a.borrow().inner)
            {
                return Ok(a.clone().unbind());
            }
            if obj.is_none()
                && let Some(kind) = subtype(given, op_flags, i)?
            {
                let made = Bound::new(py, PyArray::new(used.clone()))?;
                return match made.call_method1("view", (kind,)) {
                    Ok(v) if v.getattr("ndim")?.extract::<usize>()? == used.ndim() => {
                        Ok(v.cast_into::<PyArray>()?.unbind())
                    }
                    _ => Err(PyRuntimeError::new_err(
                        "Iterator automatic output has an array subtype which changed the \
                         dimensions of the output",
                    )),
                };
            }
            // Memory of another library stays alive through its object.
            let base = (!obj.is_none() && !obj.is_instance_of::<PyArray>()).then_some(obj);
            let base = base
                .filter(|o| to_array_kept(o, None).is_ok_and(|(a, _)| a.as_ptr() == used.as_ptr()));
            let array = PyArray {
                base: base.map(|o| o.clone().unbind()),
                ..PyArray::new(used.clone())
            };
            Py::new(py, array)
        })
        .collect()
}

impl PyNdIter {
    /// Reads the iterator of this level, unless it is closed.
    fn read<T>(&self, py: Python<'_>, f: impl FnOnce(&NdIter) -> numers::Result<T>) -> PyResult<T> {
        let levels = self.levels.try_borrow(py)?;
        levels
            .0
            .level(self.level)
            .and_then(f)
            .map_err(|e| err(py, e))
    }

    fn write<T>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Nested, usize) -> numers::Result<T>,
    ) -> PyResult<T> {
        let mut levels = self.levels.try_borrow_mut(py)?;
        f(&mut levels.0, self.level).map_err(|e| err(py, e))
    }

    /// A reset or a jump, which the inner levels of `nested_iters` follow.
    fn moved(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut NdIter) -> numers::Result<()>,
    ) -> PyResult<()> {
        self.write(py, |all, k| all.moved(k, f))
    }

    fn count(&self, py: Python<'_>) -> PyResult<usize> {
        self.read(py, |it| Ok(it.nop()))
    }

    /// The current value of an operand: a view of it, or of its buffer.
    fn element(&mut self, py: Python<'_>, i: usize) -> PyResult<Py<PyArray>> {
        let value = self.write(py, |all, k| all.level_mut(k)?.value(i))?;
        PyArray::wrap_view(self.ops[i].bind(py), value)
    }

    /// The values of all operands: one array, or a tuple of them.
    fn values(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let nop = self.count(py)?;
        if nop == 1 {
            return Ok(self.element(py, 0)?.into_any());
        }
        let all = (0..nop)
            .map(|i| self.element(py, i))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTuple::new(py, all)?.into_any().unbind())
    }

    fn operand_index(&self, py: Python<'_>, i: isize) -> PyResult<usize> {
        let nop = self.count(py)? as isize;
        let at = if i < 0 { i + nop } else { i };
        usize::try_from(at)
            .ok()
            .filter(|_| at < nop)
            .ok_or_else(|| {
                PyIndexError::new_err(format!("Iterator operand index {i} is out of bounds"))
            })
    }

    fn assign(&mut self, py: Python<'_>, i: usize, value: &Obj<'_>) -> PyResult<()> {
        let writeable = self.read(py, |it| it.check_current().map(|()| it.is_writeable(i)))?;
        if !writeable {
            return Err(PyRuntimeError::new_err(format!(
                "Iterator operand {i} is not writeable"
            )));
        }
        let to = self.element(py, i)?.borrow(py).inner.clone();
        crate::convert::set(py, &to, &[IndexItem::Ellipsis], value)
    }

    /// The operands that `key` (an int or a slice) names, and whether it is a slice.
    fn keyed(&self, key: &Obj<'_>) -> PyResult<(Vec<usize>, bool)> {
        let py = key.py();
        if let Ok(slice) = key.cast::<PySlice>() {
            let found = slice.indices(self.count(py)? as isize)?;
            if found.step != 1 {
                return Err(PyValueError::new_err(
                    "Iterator slicing only supports a step of 1",
                ));
            }
            let start = found.start as usize;
            return Ok(((start..start + found.slicelength).collect(), true));
        }
        Ok((vec![self.operand_index(py, key.extract()?)?], false))
    }
}

#[pymethods]
impl PyNdIter {
    #[new]
    #[pyo3(signature = (op, flags=None, op_flags=None, op_dtypes=None, order="K", casting="safe", op_axes=None, itershape=None, buffersize=0))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        op: &Obj<'_>,
        flags: Option<&Obj<'_>>,
        op_flags: Option<&Obj<'_>>,
        op_dtypes: Option<&Obj<'_>>,
        order: &str,
        casting: &str,
        op_axes: Option<&Obj<'_>>,
        itershape: Option<&Obj<'_>>,
        buffersize: isize,
    ) -> PyResult<Self> {
        let py = op.py();
        let Args {
            objects,
            mut specs,
            mut options,
        } = parse(op, flags, op_flags, op_dtypes, order, casting, buffersize)?;
        if let Some(all) = op_axes {
            let all = items(all)?;
            if all.len() != specs.len() {
                return Err(PyValueError::new_err(
                    "op_axes must be a tuple/list matching the number of ops",
                ));
            }
            for (spec, axes) in specs.iter_mut().zip(&all) {
                spec.axes = (!axes.is_none()).then(|| axis_list(axes)).transpose()?;
            }
        }
        options.shape = itershape.map(axis_list).transpose()?;
        let it = guard(py, "nditer", move || crate::ffi::nditer(specs, &options))?;
        let ops = operands(py, &it, &objects, op_flags)?;
        let levels = Py::new(py, Levels(it.into()))?;
        Ok(PyNdIter {
            levels,
            level: 0,
            ops,
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if !self.write(py, Nested::next)? {
            return Ok(None);
        }
        self.values(py).map(Some)
    }

    /// Moves to the next element, or chunk with an external loop; False at the end.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.iternext.html
    fn iternext(&mut self, py: Python<'_>) -> PyResult<bool> {
        self.write(py, Nested::advance)
    }

    /// Goes back to the first element.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.reset.html
    fn reset(&mut self, py: Python<'_>) -> PyResult<()> {
        self.moved(py, NdIter::reset)
    }

    /// Another iterator at the same place.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.copy.html
    fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        let it = self.read(py, NdIter::copy)?;
        Ok(PyNdIter {
            levels: Py::new(py, Levels(it.into()))?,
            level: 0,
            ops: self.ops.iter().map(|o| o.clone_ref(py)).collect(),
        })
    }

    fn __copy__(&self, py: Python<'_>) -> PyResult<Self> {
        self.copy(py)
    }

    /// Writes back buffers and temporary copies; the iterator cannot be used after.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.close.html
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        let mut levels = self.levels.try_borrow_mut(py)?;
        let (all, k) = (&mut levels.0, self.level);
        guard(py, "nditer", move || all.close(k))
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.read(slf.py(), |_| Ok(()))
            .map_err(|_| PyRuntimeError::new_err("operation on non-initialized iterator"))?;
        Ok(slf)
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&mut self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<()> {
        self.close(py)
    }

    /// Hands out chunks instead of elements from now on.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.enable_external_loop.html
    fn enable_external_loop(&mut self, py: Python<'_>) -> PyResult<()> {
        self.moved(py, NdIter::enable_external_loop)
    }

    /// Stops iterating over an axis; needs a multi-index.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.remove_axis.html
    fn remove_axis(&mut self, py: Python<'_>, i: isize) -> PyResult<()> {
        self.moved(py, |it| it.remove_axis(i))
    }

    /// Stops tracking the multi-index, which lets axes be joined.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.remove_multi_index.html
    fn remove_multi_index(&mut self, py: Python<'_>) -> PyResult<()> {
        self.moved(py, NdIter::remove_multi_index)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.count(py)
    }

    fn __getitem__(&mut self, py: Python<'_>, key: &Obj<'_>) -> PyResult<Py<PyAny>> {
        let (all, many) = self.keyed(key)?;
        if !many {
            return Ok(self.element(py, all[0])?.into_any());
        }
        let all = all
            .into_iter()
            .map(|i| self.element(py, i))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTuple::new(py, all)?.into_any().unbind())
    }

    fn __delitem__(&self, _key: &Obj<'_>) -> PyResult<()> {
        Err(PyTypeError::new_err("Cannot delete iterator elements"))
    }

    fn __setitem__(&mut self, py: Python<'_>, key: &Obj<'_>, value: &Obj<'_>) -> PyResult<()> {
        let (all, many) = self.keyed(key)?;
        if !many {
            return self.assign(py, all[0], value);
        }
        if value.len()? != all.len() {
            return Err(PyValueError::new_err(
                "Wrong size to assign to iterator slice",
            ));
        }
        for (i, value) in all.into_iter().zip(value.try_iter()?) {
            self.assign(py, i, &value?)?;
        }
        Ok(())
    }

    #[getter]
    fn value(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.values(py)
    }

    #[getter]
    fn operands<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.read(py, |_| Ok(()))?;
        PyTuple::new(py, &self.ops)
    }

    #[getter]
    fn itviews<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let views = self.read(py, |it| {
            (0..it.nop())
                .map(|i| it.view(i))
                .collect::<numers::Result<Vec<_>>>()
        })?;
        let views = views
            .into_iter()
            .zip(&self.ops)
            .map(|(view, op)| PyArray::wrap_view(op.bind(py), view))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, views)
    }

    #[getter]
    fn dtypes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let dtypes = self.read(py, |it| {
            Ok((0..it.nop()).map(|i| it.dtype(i)).collect::<Vec<_>>())
        })?;
        let dtypes = dtypes
            .into_iter()
            .map(|d| Py::new(py, PyDType::from(d)))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, dtypes)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let shape = self.read(py, |it| it.check_current().map(|()| it.shape()))?;
        PyTuple::new(py, shape)
    }

    #[getter]
    fn ndim(&self, py: Python<'_>) -> PyResult<usize> {
        self.read(py, |it| Ok(it.ndim()))
    }

    #[getter]
    fn nop(&self, py: Python<'_>) -> PyResult<usize> {
        self.count(py)
    }

    #[getter]
    fn itersize(&self, py: Python<'_>) -> PyResult<usize> {
        self.read(py, |it| Ok(it.size()))
    }

    #[getter]
    fn finished(&self, py: Python<'_>) -> PyResult<bool> {
        self.read(py, |it| Ok(it.is_finished()))
    }

    #[getter]
    fn has_delayed_bufalloc(&self, py: Python<'_>) -> PyResult<bool> {
        self.read(py, |it| Ok(it.is_delayed()))
    }

    #[getter]
    fn has_index(&self, py: Python<'_>) -> PyResult<bool> {
        self.read(py, |it| Ok(it.has_index()))
    }

    #[getter]
    fn has_multi_index(&self, py: Python<'_>) -> PyResult<bool> {
        self.read(py, |it| Ok(it.has_multi_index()))
    }

    #[getter]
    fn iterindex(&self, py: Python<'_>) -> PyResult<usize> {
        self.read(py, |it| it.check_current().map(|()| it.iter_index()))
    }

    #[setter]
    fn set_iterindex(&mut self, py: Python<'_>, i: isize) -> PyResult<()> {
        self.moved(py, |it| it.set_iter_index(i))
    }

    #[getter]
    fn iterrange(&self, py: Python<'_>) -> PyResult<(usize, usize)> {
        self.read(py, |it| Ok(it.range()))
    }

    #[setter]
    fn set_iterrange(&mut self, py: Python<'_>, range: (isize, isize)) -> PyResult<()> {
        self.moved(py, |it| it.set_range(range.0, range.1))
    }

    #[getter]
    fn index(&self, py: Python<'_>) -> PyResult<isize> {
        self.read(py, NdIter::index)
    }

    #[setter]
    fn set_index(&mut self, py: Python<'_>, i: isize) -> PyResult<()> {
        self.moved(py, |it| it.set_index(i))
    }

    #[getter]
    fn multi_index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.read(py, NdIter::multi_index)?)
    }

    #[setter]
    fn set_multi_index(
        &mut self,
        py: Python<'_>,
        #[pyo3(from_py_with = sized)] index: Vec<isize>,
    ) -> PyResult<()> {
        self.moved(py, |it| it.set_multi_index(&index))
    }
}

/// Iterators for nested loops, each over some of the axes; the first is the outermost loop.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.nested_iters.html
#[pyfunction]
#[pyo3(signature = (op, axes, flags=None, op_flags=None, op_dtypes=None, order="K", casting="safe", buffersize=0))]
#[allow(clippy::too_many_arguments)]
pub fn nested_iters<'py>(
    op: &Obj<'py>,
    axes: &Obj<'py>,
    flags: Option<&Obj<'py>>,
    op_flags: Option<&Obj<'py>>,
    op_dtypes: Option<&Obj<'py>>,
    order: &str,
    casting: &str,
    buffersize: isize,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = op.py();
    let axes = items(axes)?
        .iter()
        .map(axis_list)
        .collect::<PyResult<Vec<_>>>()?;
    let Args {
        objects,
        specs,
        options,
    } = parse(op, flags, op_flags, op_dtypes, order, casting, buffersize)?;
    let all = guard(py, "nested_iters", move || {
        crate::ffi::nested_iters(specs, &axes, &options)
    })?;
    let ops = operands(
        py,
        all.level(0).map_err(|e| err(py, e))?,
        &objects,
        op_flags,
    )?;
    let depth = all.depth();
    let levels = Py::new(py, Levels(all))?;
    let iters = (0..depth)
        .map(|level| {
            let ops = ops.iter().map(|o| o.clone_ref(py)).collect();
            let levels = levels.clone_ref(py);
            Py::new(py, PyNdIter { levels, level, ops })
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, iters)
}
