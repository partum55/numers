//! `a.flat`: reading, writing and iterating over an array in C order (`numpy.flatiter`).
#![forbid(unsafe_code)]

use std::ffi::CStr;

use pyo3::class::basic::CompareOp;
use pyo3::exceptions::{PyDeprecationWarning, PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyList, PySlice, PyTuple};

use numers::index::{IndexItem, IndexOutput, flat_get, flat_set};
use numers::{Array, Error, INTP, Order};

use crate::array::PyArray;
use crate::convert::{index_item, sized, to_array};
use crate::error::{check_imaginary, guard, guard_casts, guard_sized, guard_view};

type Obj<'py> = Bound<'py, PyAny>;

/// The iterator behind `a.flat`; its position only matters to `next()`, `index` and `coords`.
#[pyclass(name = "flatiter", module = "numers")]
pub struct FlatIter {
    array: Py<PyArray>,
    /// The array that `array` is broadcast from (the iterators of `numers.broadcast`).
    source: Option<Py<PyArray>>,
    index: usize,
}

/// The flat iterator over `a` broadcast to `shape`, with `a` as its `base`.
#[pyfunction]
pub fn _flat_over(
    py: Python<'_>,
    a: &Bound<'_, PyArray>,
    #[pyo3(from_py_with = crate::convert::sized)] shape: Vec<usize>,
) -> PyResult<FlatIter> {
    let inner = a.borrow().inner.clone();
    if inner.shape() == shape {
        return Ok(FlatIter::new(a));
    }
    let wide = guard(py, "broadcast", || inner.broadcast_to(&shape))?;
    Ok(FlatIter {
        source: Some(a.clone().unbind()),
        ..FlatIter::new(&Bound::new(py, PyArray::new(wide))?)
    })
}

const INVALID: &str = "only integers, slices (`:`), ellipsis (`...`) and integer or boolean arrays \
                       are valid indices";

fn deprecated(py: Python<'_>, msg: &CStr) -> PyResult<()> {
    PyErr::warn(py, &py.get_type::<PyDeprecationWarning>(), msg, 1)
}

/// The one index of `a.flat[key]`, with the (deprecated) extras NumPy takes: a bare `True` or
/// `False`, floats and lists of floats.
fn flat_key(key: &Obj<'_>, len: usize) -> PyResult<IndexItem> {
    let py = key.py();
    let too_many = |n: usize| {
        PyIndexError::new_err(format!(
            "too many indices for flat iterator: flat iterator is 1-dimensional, but {n} were indexed"
        ))
    };
    if let Ok(t) = key.cast::<PyTuple>() {
        return match t.len() {
            0 => Ok(IndexItem::Ellipsis),
            1 => flat_key(&t.get_item(0)?, len),
            n => Err(too_many(n)),
        };
    }
    if let Ok(b) = key.cast::<PyBool>() {
        deprecated(
            py,
            c"Indexing flat iterators with a 0-dimensional boolean index is deprecated and may be \
              removed in a future version. (Deprecated NumPy 2.4)",
        )?;
        return Ok(match b.is_true() {
            true => IndexItem::Int(0),
            false => IndexItem::Slice {
                start: Some(0),
                stop: Some(0),
                step: None,
            },
        });
    }
    let item = index_item(key).or_else(|e| {
        let floats = key.is_instance_of::<PyFloat>() || key.is_instance_of::<PyList>();
        let a = match to_array(key, None) {
            Ok((a, _)) if floats && a.dtype().is_float() => a,
            _ if key.is_instance_of::<PySlice>() => return Err(e),
            _ => return Err(PyIndexError::new_err(INVALID)),
        };
        deprecated(
            py,
            c"Invalid non-array indices for iterator objects are deprecated and will be removed in \
              a future version. (Deprecated NumPy 2.4)",
        )?;
        let a = guard(py, "index", || a.astype(INTP))?;
        Ok(IndexItem::IntArray(a))
    })?;
    match item {
        IndexItem::NewAxis => Err(PyIndexError::new_err(INVALID)),
        IndexItem::IntArray(a) if a.ndim() == 0 => {
            let i = guard(py, "index", || a.get_scalar(&[]))?.to_i64();
            Ok(IndexItem::Int(i.unwrap_or(isize::MAX as i64) as isize))
        }
        IndexItem::BoolMask(m) if m.ndim() == 0 || key.is_instance_of::<PyList>() => {
            Err(PyIndexError::new_err(
                "boolean indices for iterators are not supported because of previous behavior that \
                 was confusing (valid boolean indices are expected to work in the future)",
            ))
        }
        IndexItem::BoolMask(m) if m.ndim() > 1 => Err(too_many(m.ndim())),
        IndexItem::BoolMask(m) if m.len() != len => Err(PyIndexError::new_err(format!(
            "boolean index did not match indexed flat iterator along axis 0; size of axis is {len} \
             but size of corresponding boolean axis is {}",
            m.len()
        ))),
        item => Ok(item),
    }
}

impl FlatIter {
    pub fn new(array: &Bound<'_, PyArray>) -> Self {
        FlatIter {
            array: array.clone().unbind(),
            source: None,
            index: 0,
        }
    }

    fn inner(&self, py: Python<'_>) -> Array {
        self.array.borrow(py).inner.clone()
    }

    /// The elements as a 1-d array: the memory of the array itself if that is in C order.
    pub fn ravel(&self, py: Python<'_>) -> PyResult<(Array, Option<Py<PyAny>>)> {
        let a = self.inner(py);
        let mut r = guard(py, "flat", || a.ravel(Order::C))?;
        let shared = r.shares_storage(&a);
        if !shared {
            // NumPy: writing to this copy would be lost.
            r.set_read_only();
        }
        Ok((r, shared.then(|| self.array.clone_ref(py).into_any())))
    }

    fn array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray>> {
        let (inner, base) = self.ravel(py)?;
        Bound::new(py, PyArray { inner, base })
    }
}

#[pymethods]
impl FlatIter {
    #[getter]
    fn base(&self, py: Python<'_>) -> Py<PyArray> {
        self.source.as_ref().unwrap_or(&self.array).clone_ref(py)
    }

    #[getter]
    fn index(&self) -> usize {
        self.index
    }

    /// The N-d position of the element that `next()` gives.
    #[getter]
    fn coords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let a = self.inner(py);
        let mut rest = self.index;
        let mut at = vec![0; a.ndim()];
        for (i, (c, &n)) in at.iter_mut().zip(a.shape()).enumerate().rev() {
            // The first axis runs on past the end, as in NumPy.
            (*c, rest) = if i == 0 {
                (rest, 0)
            } else {
                (rest % n.max(1), rest / n.max(1))
            };
        }
        PyTuple::new(py, at)
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.array.borrow(py).inner.len()
    }

    fn __iter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let a = self.inner(py);
        if self.index >= a.len() {
            return Ok(None);
        }
        let at = IndexItem::Int(self.index as isize);
        let item = guard_view(py, "flat", || flat_get(&a, &at))?;
        self.index += 1;
        self.wrap(py, item).map(Some)
    }

    fn __getitem__(&self, py: Python<'_>, key: &Obj<'_>) -> PyResult<Py<PyAny>> {
        let a = self.inner(py);
        let key = flat_key(key, a.len())?;
        let work = if matches!(key, IndexItem::Int(_)) {
            0
        } else {
            a.len()
        };
        let item =
            guard_sized(py, "flat", work, || flat_get(&a, &key)).map_err(|e| self.bounds(py, e))?;
        self.wrap(py, item)
    }

    fn __setitem__(&self, py: Python<'_>, key: &Obj<'_>, value: &Obj<'_>) -> PyResult<()> {
        let a = self.inner(py);
        if key.cast::<PyTuple>().is_ok_and(|t| t.is_empty()) {
            return Err(PyIndexError::new_err(
                "Assigning to a flat iterator with a 0-D index is not supported",
            ));
        }
        let key = flat_key(key, a.len())?;
        let single = || PyValueError::new_err("Error setting single item of array.");
        if !a.is_writeable() {
            return Err(PyValueError::new_err("underlying array is read-only"));
        }
        let one = matches!(key, IndexItem::Int(_));
        if one {
            guard(py, "flat", || flat_get(&a, &key)).map_err(|e| self.bounds(py, e))?;
        }
        let v = match to_array(value, Some(a.dtype())) {
            Ok((v, _)) if !one || v.ndim() == 0 => v,
            Err(e) if !one => return Err(e),
            _ => return Err(single()),
        };
        check_imaginary(py, v.dtype(), a.dtype())?;
        guard_casts(py, "flat", v.len(), || flat_set(&a, &key, &v)).map_err(|e| self.bounds(py, e))
    }

    fn __delitem__(&self, _key: &Obj<'_>) -> PyResult<()> {
        Err(PyTypeError::new_err("Cannot delete iterator elements"))
    }

    fn __richcmp__<'py>(
        &self,
        py: Python<'py>,
        other: &Obj<'py>,
        op: CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.array(py)?.rich_compare(other, op)
    }

    /// The elements as a new 1-d array.
    fn copy(&self, py: Python<'_>) -> PyResult<PyArray> {
        let inner = self.inner(py);
        let flat = guard(py, "copy", || inner.try_flatten(Order::C))?;
        Ok(PyArray::new(flat))
    }

    #[pyo3(signature = (dtype=None, /, *, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Obj<'py>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.array(py)?.call_method1("__array__", (dtype, copy))
    }
}

impl FlatIter {
    fn wrap(&self, py: Python<'_>, item: IndexOutput) -> PyResult<Py<PyAny>> {
        match item {
            IndexOutput::Scalar(s) => crate::scalar::to_py(py, s),
            IndexOutput::Element(e) => {
                crate::scalar::element_to_py(py, e, Some(self.array.bind(py)))
            }
            IndexOutput::Array(r) => Ok(Py::new(py, PyArray::new(r))?.into_any()),
        }
    }

    /// NumPy's text for a position outside the iterator.
    fn bounds(&self, py: Python<'_>, e: PyErr) -> PyErr {
        let text = e.value(py).to_string();
        match text.split_once(" for axis with ") {
            Some((head, size)) if e.is_instance_of::<PyIndexError>(py) => {
                PyIndexError::new_err(format!("{head} for {size}"))
            }
            _ => e,
        }
    }
}

#[pymethods]
impl PyArray {
    /// A 1-D iterator over the array.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flat.html
    #[getter]
    fn flat(slf: &Bound<'_, Self>) -> FlatIter {
        FlatIter::new(slf)
    }

    /// `a.flat = values`: `values` in C order, repeated as often as needed.
    #[setter(flat)]
    fn set_flat(slf: &Bound<'_, Self>, value: &Obj<'_>) -> PyResult<()> {
        let a = slf.borrow().inner.clone();
        let v = to_array(value, Some(a.dtype()))?.0;
        check_imaginary(slf.py(), v.dtype(), a.dtype())?;
        guard_casts(slf.py(), "flat", a.len(), || {
            flat_set(&a, &IndexItem::Ellipsis, &v)
        })
    }

    /// Gives the array another shape in place, dropping elements or adding zeros. Refused while
    /// anything else may use the memory, unless `refcheck` is off (then the others keep the old
    /// memory, where NumPy would leave them with freed memory).
    #[pyo3(signature = (*new_shape, refcheck=true))]
    fn resize(
        slf: &Bound<'_, Self>,
        new_shape: &Bound<'_, PyTuple>,
        refcheck: bool,
    ) -> PyResult<()> {
        let py = slf.py();
        let dims: Vec<isize> = match new_shape.len() {
            0 => return Ok(()),
            1 if new_shape.get_item(0)?.is_none() => return Ok(()),
            1 => {
                let one = new_shape.get_item(0)?;
                match one.extract::<isize>() {
                    Ok(n) => vec![n],
                    Err(_) => sized(&one)?,
                }
            }
            _ => new_shape.extract()?,
        };
        let shape = dims
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| PyValueError::new_err("negative dimensions not allowed"))?;
        // A call holds one reference besides the variable's own; from Python 3.14 on it borrows.
        let own = if py.version_info() >= (3, 14) { 1 } else { 2 };
        let refs = crate::ffi::refcount(slf.as_any());
        let mut me = slf.borrow_mut();
        if !me.inner.is_writeable() {
            return Err(PyValueError::new_err("resize is read-only"));
        }
        let single = me.inner.is_c_contiguous() || me.inner.is_f_contiguous();
        // There, two references can also be one variable and the call, and NumPy says so.
        let unsure = own == 1
            && refs == 2
            && std::sync::Arc::strong_count(me.inner.storage()) == 1
            && me.inner.storage().exports() == 0;
        let resizes = shape.iter().product::<usize>() != me.inner.len();
        if resizes && (me.base.is_some() || me.inner.storage().is_mapped()) && single {
            return Err(PyValueError::new_err(
                "cannot resize this array: it does not own its data",
            ));
        }
        let inner = &mut me.inner;
        let done = py.detach(|| {
            if refcheck && resizes && single && refs > own {
                return Err(Error::Shared);
            }
            numers::manip::resize_in_place(inner, &shape, refcheck)
        });
        done.map_err(|e| match e {
            Error::InvalidValue => {
                PyValueError::new_err("resize only works on single-segment arrays")
            }
            Error::Shared if unsure => PyValueError::new_err(
                "cannot resize an array that may be referenced by another object.\nIt is possible \
                 that this is a false positive.\nIf you are sure that the array is uniquely \
                 referenced, set refcheck=False.",
            ),
            Error::Shared => PyValueError::new_err(
                "cannot resize an array that references or is referenced\nby another object in \
                 this way.\nUse the np.resize function to get a new resized copy or\n set \
                 refcheck=False to disable this check",
            ),
            e => crate::error::to_py(py, e, "resize"),
        })
    }
}
