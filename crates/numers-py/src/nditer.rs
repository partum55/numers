//! `numers.nditer` and `numers.nested_iters`: the core iterator of [`numers::nditer`].
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PySlice, PyString, PyTuple};

use numers::index::IndexItem;
use numers::nditer::{self, IterOptions, NdIter, OpSpec, flag};
use numers::{Array, Casting, DType};

use crate::array::PyArray;
use crate::convert::{parse_order, to_array};
use crate::dtype::{PyDType, to_dtype};
use crate::error::{guard, to_py};

type Obj<'py> = Bound<'py, PyAny>;

/// Iterates over the elements of several arrays broadcast together, in the order of their memory.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.html
#[pyclass(name = "nditer", module = "numers")]
pub struct PyNdIter {
    /// `None` once closed.
    it: Option<NdIter>,
    ops: Vec<Py<PyArray>>,
    /// Whether `__next__` has handed out the first value.
    started: bool,
    finished: bool,
    /// The next level of `nested_iters`.
    nested: Option<Py<PyNdIter>>,
}

fn err(py: Python<'_>, e: numers::Error) -> PyErr {
    to_py(py, e, "nditer")
}

fn past_the_end() -> PyErr {
    PyValueError::new_err("Iterator is past the end")
}

fn is_list(obj: &Obj<'_>) -> bool {
    obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>()
}

fn items<'py>(obj: &Obj<'py>) -> PyResult<Vec<Obj<'py>>> {
    obj.try_iter()?.collect()
}

fn names(obj: &Obj<'_>, what: &str) -> PyResult<Vec<String>> {
    if !is_list(obj) {
        return Err(PyValueError::new_err(format!(
            "{what} must be a list or tuple of strings"
        )));
    }
    items(obj)?.iter().map(|s| s.extract()).collect()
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
        let own = own.unwrap_or(match obj.is_none() {
            true => flag::WRITEONLY | flag::ALLOCATE,
            false => flag::READONLY,
        });
        let array = if obj.is_none() {
            None
        } else {
            let (array, owner) = to_array(obj, None)?;
            if owner.is_none() && own & (flag::READWRITE | flag::WRITEONLY) != 0 {
                return Err(PyTypeError::new_err(
                    "Iterator operand is flagged as writeable, but is an object which cannot be \
                     written back to via WRITEBACKIFCOPY",
                ));
            }
            Some(array)
        };
        specs.push(OpSpec {
            array,
            flags: own,
            dtype,
            axes: None,
        });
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
fn operands(py: Python<'_>, it: &NdIter, given: &[Obj<'_>]) -> PyResult<Vec<Py<PyArray>>> {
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
            // Memory of another library stays alive through its object.
            let base = (!obj.is_none() && !obj.is_instance_of::<PyArray>()).then_some(obj);
            let base =
                base.filter(|o| to_array(o, None).is_ok_and(|(a, _)| a.as_ptr() == used.as_ptr()));
            let array = PyArray {
                base: base.map(|o| o.clone().unbind()),
                ..PyArray::new(used.clone())
            };
            Py::new(py, array)
        })
        .collect()
}

impl PyNdIter {
    fn wrap(it: NdIter, ops: Vec<Py<PyArray>>) -> Self {
        let (start, end) = it.range();
        PyNdIter {
            finished: start >= end,
            it: Some(it),
            ops,
            started: false,
            nested: None,
        }
    }

    fn open(&self) -> PyResult<&NdIter> {
        self.it
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Iterator is invalid"))
    }

    fn open_mut(&mut self) -> PyResult<&mut NdIter> {
        self.it
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("Iterator is invalid"))
    }

    /// The iterator, if it stands at an element.
    fn current(&self) -> PyResult<&NdIter> {
        let it = self.open()?;
        if self.finished {
            return Err(past_the_end());
        }
        Ok(it)
    }

    /// Starts the inner levels of `nested_iters` again, at this one's element.
    fn sync(&self, py: Python<'_>) -> PyResult<()> {
        let Some(child) = &self.nested else {
            return Ok(());
        };
        let places = self.open()?.places();
        let mut child = child.bind(py).borrow_mut();
        let it = child.open_mut()?;
        it.reset_at(places).map_err(|e| err(py, e))?;
        let (start, end) = it.range();
        child.started = false;
        child.finished = start >= end;
        child.sync(py)
    }

    /// After a jump: nothing handed out yet at the new place.
    fn restart(&mut self, py: Python<'_>) -> PyResult<()> {
        let (start, end) = self.open()?.range();
        self.started = false;
        self.finished = start >= end;
        self.sync(py)
    }

    fn step(&mut self, py: Python<'_>) -> PyResult<bool> {
        let finished = self.finished;
        let it = self.open_mut()?;
        if finished || !it.advance().map_err(|e| err(py, e))? {
            self.finished = true;
            return Ok(false);
        }
        self.sync(py)?;
        Ok(true)
    }

    /// The current value of an operand: a view of it, or of its buffer.
    fn element(&mut self, py: Python<'_>, i: usize) -> PyResult<Py<PyArray>> {
        self.current()?;
        let value = self.open_mut()?.value(i).map_err(|e| err(py, e))?;
        PyArray::wrap_view(self.ops[i].bind(py), value)
    }

    /// The values of all operands: one array, or a tuple of them.
    fn values(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let nop = self.open()?.nop();
        if nop == 1 {
            return Ok(self.element(py, 0)?.into_any());
        }
        let all = (0..nop)
            .map(|i| self.element(py, i))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTuple::new(py, all)?.into_any().unbind())
    }

    fn operand_index(&self, i: isize) -> PyResult<usize> {
        let nop = self.open()?.nop() as isize;
        let at = if i < 0 { i + nop } else { i };
        usize::try_from(at)
            .ok()
            .filter(|_| at < nop)
            .ok_or_else(|| {
                PyIndexError::new_err(format!("Iterator operand index {i} is out of bounds"))
            })
    }

    fn assign(&mut self, py: Python<'_>, i: usize, value: &Obj<'_>) -> PyResult<()> {
        if !self.current()?.is_writeable(i) {
            return Err(PyRuntimeError::new_err(format!(
                "Iterator operand {i} is not writeable"
            )));
        }
        let to = self.element(py, i)?.borrow(py).inner.clone();
        crate::convert::set(py, &to, &[IndexItem::Ellipsis], value)
    }

    /// The operands that `key` (an int or a slice) names, and whether it is a slice.
    fn keyed(&self, key: &Obj<'_>) -> PyResult<(Vec<usize>, bool)> {
        if let Ok(slice) = key.cast::<PySlice>() {
            let found = slice.indices(self.open()?.nop() as isize)?;
            if found.step != 1 {
                return Err(PyValueError::new_err(
                    "Iterator slicing only supports a step of 1",
                ));
            }
            let start = found.start as usize;
            return Ok(((start..start + found.slicelength).collect(), true));
        }
        Ok((vec![self.operand_index(key.extract()?)?], false))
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
        let it = guard(py, "nditer", move || NdIter::new(specs, &options))?;
        let ops = operands(py, &it, &objects)?;
        Ok(PyNdIter::wrap(it, ops))
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.open()?;
        if self.finished || (self.started && !self.step(py)?) {
            return Ok(None);
        }
        self.started = true;
        self.values(py).map(Some)
    }

    /// Moves to the next element, or chunk with an external loop; False at the end.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.iternext.html
    fn iternext(&mut self, py: Python<'_>) -> PyResult<bool> {
        self.step(py)
    }

    /// Goes back to the first element.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.reset.html
    fn reset(&mut self, py: Python<'_>) -> PyResult<()> {
        self.open_mut()?.reset().map_err(|e| err(py, e))?;
        self.restart(py)
    }

    /// Another iterator at the same place.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.copy.html
    fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        let it = self.open()?.copy().map_err(|e| err(py, e))?;
        Ok(PyNdIter {
            it: Some(it),
            ops: self.ops.iter().map(|o| o.clone_ref(py)).collect(),
            started: self.started,
            finished: self.finished,
            nested: None,
        })
    }

    fn __copy__(&self, py: Python<'_>) -> PyResult<Self> {
        self.copy(py)
    }

    /// Writes back buffers and temporary copies; the iterator cannot be used after.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.close.html
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(mut it) = self.it.take() {
            guard(py, "nditer", move || it.close())?;
        }
        Ok(())
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.open()?;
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
        self.open_mut()?
            .enable_external_loop()
            .map_err(|e| err(py, e))?;
        self.restart(py)
    }

    /// Stops iterating over an axis; needs a multi-index.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.remove_axis.html
    fn remove_axis(&mut self, py: Python<'_>, i: isize) -> PyResult<()> {
        self.open_mut()?.remove_axis(i).map_err(|e| err(py, e))?;
        self.restart(py)
    }

    /// Stops tracking the multi-index, which lets axes be joined.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.nditer.remove_multi_index.html
    fn remove_multi_index(&mut self, py: Python<'_>) -> PyResult<()> {
        self.open_mut()?
            .remove_multi_index()
            .map_err(|e| err(py, e))?;
        self.restart(py)
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.open()?.nop())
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
        self.open()?;
        PyTuple::new(py, &self.ops)
    }

    #[getter]
    fn itviews<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let it = self.open()?;
        let views = (0..it.nop())
            .map(|i| {
                let view = it.view(i).map_err(|e| err(py, e))?;
                PyArray::wrap_view(self.ops[i].bind(py), view)
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, views)
    }

    #[getter]
    fn dtypes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let it = self.open()?;
        let dtypes = (0..it.nop())
            .map(|i| Py::new(py, PyDType::from(it.dtype(i))))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, dtypes)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.current()?.shape())
    }

    #[getter]
    fn ndim(&self) -> PyResult<usize> {
        Ok(self.open()?.ndim())
    }

    #[getter]
    fn nop(&self) -> PyResult<usize> {
        Ok(self.open()?.nop())
    }

    #[getter]
    fn itersize(&self) -> PyResult<usize> {
        Ok(self.open()?.size())
    }

    #[getter]
    fn finished(&self) -> PyResult<bool> {
        self.open()?;
        Ok(self.finished)
    }

    #[getter]
    fn has_delayed_bufalloc(&self) -> PyResult<bool> {
        Ok(self.open()?.is_delayed())
    }

    #[getter]
    fn has_index(&self) -> PyResult<bool> {
        Ok(self.open()?.has_index())
    }

    #[getter]
    fn has_multi_index(&self) -> PyResult<bool> {
        Ok(self.open()?.has_multi_index())
    }

    #[getter]
    fn iterindex(&self) -> PyResult<usize> {
        Ok(self.current()?.iter_index())
    }

    #[setter]
    fn set_iterindex(&mut self, py: Python<'_>, i: isize) -> PyResult<()> {
        self.open_mut()?.set_iter_index(i).map_err(|e| err(py, e))?;
        self.restart(py)
    }

    #[getter]
    fn iterrange(&self) -> PyResult<(usize, usize)> {
        Ok(self.open()?.range())
    }

    #[setter]
    fn set_iterrange(&mut self, py: Python<'_>, range: (isize, isize)) -> PyResult<()> {
        self.open_mut()?
            .set_range(range.0, range.1)
            .map_err(|e| err(py, e))?;
        self.restart(py)
    }

    #[getter]
    fn index(&self, py: Python<'_>) -> PyResult<isize> {
        let it = self.open()?;
        if it.has_index() && self.finished {
            return Err(past_the_end());
        }
        it.index().map_err(|e| err(py, e))
    }

    #[setter]
    fn set_index(&mut self, py: Python<'_>, i: isize) -> PyResult<()> {
        self.open_mut()?.set_index(i).map_err(|e| err(py, e))?;
        self.restart(py)
    }

    #[getter]
    fn multi_index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let it = self.open()?;
        if it.has_multi_index() && self.finished {
            return Err(past_the_end());
        }
        PyTuple::new(py, it.multi_index().map_err(|e| err(py, e))?)
    }

    #[setter]
    fn set_multi_index(&mut self, py: Python<'_>, index: Vec<isize>) -> PyResult<()> {
        self.open_mut()?
            .set_multi_index(&index)
            .map_err(|e| err(py, e))?;
        self.restart(py)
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
    let iters = guard(py, "nested_iters", move || {
        nditer::nested(specs, &axes, &options)
    })?;
    let ops = operands(py, &iters[0], &objects)?;
    let mut levels: Vec<Py<PyNdIter>> = Vec::with_capacity(iters.len());
    for it in iters.into_iter().rev() {
        let ops = ops.iter().map(|o| o.clone_ref(py)).collect();
        let mut level = PyNdIter::wrap(it, ops);
        level.nested = levels.last().map(|l| l.clone_ref(py));
        levels.push(Py::new(py, level)?);
    }
    levels.reverse();
    PyTuple::new(py, levels)
}
