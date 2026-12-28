//! `numers.Array`, the one array type of numers, on the core [`numers::Array`].
//!
//! # Adding a method
//!
//! A method converts its arguments, calls one core function inside [`guard`] (which releases
//! the GIL, reports floating-point events and maps core errors), and wraps the result:
//! [`PyArray::derived`] for a view of `self` (it sets `base`), [`result`] for anything new
//! (a 0-d result becomes a numers scalar, as in NumPy). `sum` and `transpose` below are the
//! worked examples:
//!
//! ```ignore
//! #[pyo3(signature = (axis=None, dtype=None, out=None, keepdims=false))]
//! fn sum(slf: &Bound<'_, Self>, axis: Option<&Bound<'_, PyAny>>, dtype: Option<&Bound<'_, PyAny>>,
//!        out: Option<Bound<'_, PyArray>>, keepdims: bool) -> PyResult<Py<PyAny>> {
//!     let (axes, dtype) = (axes_of(axis)?, dtype.map(to_dtype).transpose()?);
//!     let (a, o) = (slf.borrow().inner.clone(), out.as_ref().map(|o| o.borrow().inner.clone()));
//!     let opts = ReduceOptions { keepdims, dtype, out: o.as_ref().map(shared_mut), ..Default::default() };
//!     let r = guard(slf.py(), "add", || reduce_with(&a, Reduction::Sum, axes.as_deref(), opts))?;
//!     result(slf.py(), r, out)
//! }
//! ```
//!
//! Functions (`numers.sum(a, ...)`) are Python in `numers/__init__.py` calling the method, or
//! `#[pyfunction]`s that turn their array arguments into core arrays with
//! [`crate::convert::to_array`]. Ufuncs go through [`ufunc`], which does NEP 50.
#![forbid(unsafe_code)]

use pyo3::exceptions::{
    PyAttributeError, PyKeyError, PyNotImplementedError, PyOverflowError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDict, PyFloat, PyGenericAlias, PyInt, PyList, PyMemoryView, PyString,
    PyTuple, PyType,
};

use numers::index::{IndexItem, IndexOutput};
use numers::reduce::Reduction;
use numers::ufunc::{Gufunc, Input, Ufunc};
use numers::{Array, Casting, CopyOrder, DType, Element, Order, Scalar};

use crate::convert::{index_key, parse_order, sized, tolist, whole, whole_list};
use crate::dtype::{PyDType, shaped_dtype, to_dtype};
use crate::error::{
    RELEASE_GIL, check_cast, check_imaginary, check_scalar_cast, complex_warning, deprecated,
    guard, guard_casts, guard_sized, guard_view,
};
use crate::ffi::shared_mut;
use crate::memmap::Memmap;
use crate::scalar::{self, Operand};

type Obj<'py> = Bound<'py, PyAny>;

/// Iterates the first axis of an array, one item at a time: a view of huge size has more items
/// than there is memory for.
#[pyclass(name = "arrayiterator", module = "numers")]
pub struct ArrayIter {
    array: Py<PyArray>,
    /// The elements of a 1-d array of numbers or times.
    flat: Option<Array>,
    at: usize,
    n: usize,
}

#[pymethods]
impl ArrayIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// So that `list(a)` of a huge view raises `MemoryError` at once.
    fn __length_hint__(&self) -> usize {
        self.n - self.at
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if self.at == self.n {
            return Ok(None);
        }
        let i = self.at;
        let item = match &self.flat {
            Some(a) => {
                let s = a
                    .get_scalar(&[i])
                    .map_err(|e| crate::error::to_py(py, e, "iter"))?;
                scalar::to_py(py, s)?
            }
            None => PyArray::__getitem__(
                self.array.bind(py),
                &(i as isize).into_pyobject(py)?.into_any(),
            )?,
        };
        self.at += 1;
        Ok(Some(item))
    }
}

/// An n-dimensional array of elements of one dtype: numers' `numpy.ndarray`, also named `numers.ndarray`.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html
#[pyclass(weakref, name = "Array", module = "numers", subclass)]
pub struct PyArray {
    pub inner: Array,
    /// The object whose memory this array uses (`ndarray.base`): the array it is a view of, or
    /// the foreign object (a NumPy array, a `memoryview`) it was made on. `None` if it owns it.
    pub base: Option<Py<PyAny>>,
}

impl PyArray {
    pub fn new(inner: Array) -> Self {
        PyArray { inner, base: None }
    }

    /// `inner`, made from `parent`: if they share memory, its base is `parent`, or the array
    /// `parent` is a view of, as NumPy collapses chains of views.
    pub fn derived(parent: &Bound<'_, PyArray>, inner: Array) -> Self {
        let py = parent.py();
        let p = parent.borrow();
        let base = inner.shares_storage(&p.inner).then(|| match &p.base {
            // As NumPy, the chain of bases is as short as the class allows: a subclass is one itself.
            Some(b)
                if b.bind(py).is_instance_of::<PyArray>() && !derived_class(parent.as_any()) =>
            {
                b.clone_ref(py)
            }
            _ => parent.clone().into_any().unbind(),
        });
        PyArray { inner, base }
    }

    /// `a.view(dtype)`.
    fn view_dtype(slf: &Bound<'_, Self>, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Array> {
        let a = slf.borrow().inner.clone();
        let to = dtype.map(to_dtype).transpose()?.unwrap_or(a.dtype());
        if to.size() != a.itemsize() {
            let refused = match (a.shape().last(), a.strides().last()) {
                (Some(&n), Some(&s)) if n != 1 && !a.is_empty() && s != a.itemsize() as isize => {
                    "To change to a dtype of a different size, the last axis must be contiguous"
                }
                (None, _) => {
                    "Changing the dtype of a 0d array is only supported if the itemsize is unchanged"
                }
                _ => "",
            };
            if !refused.is_empty() {
                return Err(PyValueError::new_err(refused));
            }
        }
        guard_view(slf.py(), "view", || a.view_as(to))
    }

    /// [`PyArray::derived`] as an object: a `memmap` if `slf` is one and shares its file.
    pub fn wrap_view(slf: &Bound<'_, Self>, inner: Array) -> PyResult<Py<PyArray>> {
        let view = PyArray::derived(slf, inner);
        if derived_class(slf.as_any()) {
            let out = Self::of_kind(slf, slf.get_type().as_any(), &view)?;
            return Ok(out.cast_into::<PyArray>()?.unbind());
        }
        if view.inner.storage().is_mapped()
            && let Ok(m) = slf.cast::<Memmap>()
        {
            return Memmap::of(m, view);
        }
        Py::new(slf.py(), view)
    }

    /// `view` as an array of the subclass `kind`, which takes over what it needs from `parent`.
    fn of_kind<'py>(
        parent: &Bound<'py, Self>,
        kind: &Bound<'py, PyAny>,
        view: &Self,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = parent.py();
        let out = py
            .get_type::<PyArray>()
            .call_method1("__new__", (kind, (0,)))?;
        let mut me = out.cast::<PyArray>()?.borrow_mut();
        me.inner = view.inner.clone();
        me.base = view.base.as_ref().map(|b| b.clone_ref(py));
        drop(me);
        // A subclass written in Python takes over what it needs from `parent`.
        let hook = pyo3::intern!(py, "__array_finalize__");
        if !kind
            .getattr(hook)?
            .is(&py.get_type::<PyArray>().getattr(hook)?)
        {
            kind.getattr(hook)?.call1((&out, parent))?;
        }
        Ok(out)
    }

    /// `inner`, the real or imaginary part of `slf`, as an array of the class of `slf`.
    fn part(slf: &Bound<'_, Self>, inner: Array) -> PyResult<Py<PyArray>> {
        if slf.is_exact_instance_of::<PyArray>() || slf.cast::<Memmap>().is_ok() {
            return Self::wrap_view(slf, inner);
        }
        let view = PyArray::derived(slf, inner);
        let out = Self::of_kind(slf, slf.get_type().as_any(), &view)?;
        Ok(out.cast_into::<PyArray>()?.unbind())
    }

    pub fn set_writeable(&mut self, py: Python<'_>, on: bool) -> PyResult<()> {
        if !on {
            self.inner.set_read_only();
            return Ok(());
        }
        if self.inner.is_writeable() {
            return Ok(());
        }
        let allowed = match &self.base {
            None => !self.inner.storage().is_read_only(),
            Some(b) => match b.bind(py).cast::<PyArray>() {
                Ok(arr) => arr.borrow().inner.is_writeable(),
                Err(_) => crate::ffi::buffer_writable(b.bind(py)) || interface_writable(b.bind(py)),
            },
        };
        if !allowed {
            return Err(PyValueError::new_err(
                "cannot set WRITEABLE flag to True of this array",
            ));
        }
        let a = &self.inner;
        self.inner = guard(py, "setflags", || {
            Array::new(
                a.storage().clone(),
                a.offset(),
                a.dtype(),
                a.shape(),
                a.strides(),
                true,
            )
        })?;
        Ok(())
    }
}

/// NumPy reads `<f16` as its own 80-bit long double, so float128 is not handed to it.
const NO_NUMPY_FLOAT128: &str = "NumPy has no type for float128: convert with astype('float64')";

fn interface_writable(obj: &Bound<'_, PyAny>) -> bool {
    let readonly = || -> PyResult<bool> {
        obj.getattr("__array_interface__")?
            .get_item("data")?
            .get_item(1)?
            .extract()
    };
    readonly().is_ok_and(|ro| !ro)
}

/// NumPy, if one of `classes` is a subclass of `numpy.ndarray`; `None` without NumPy loaded, which
/// numers does not import for this.
fn numpy_for<'py>(
    py: Python<'py>,
    classes: &[&Bound<'py, PyAny>],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    for class in classes {
        let Ok(class) = class.cast::<pyo3::types::PyType>() else {
            continue;
        };
        if class.is_subclass_of::<PyArray>()? {
            continue; // the common `view(numers class)`
        }
        // A numers scalar type, which holds its dtype: no NumPy class.
        let dtype = class.getattr_opt(pyo3::intern!(py, "dtype"))?;
        if dtype.is_some_and(|d| d.is_instance_of::<crate::dtype::PyDType>()) {
            continue;
        }
        let modules = py.import("sys")?.getattr("modules")?;
        let numpy = modules.cast_into::<PyDict>()?.get_item("numpy")?;
        // `None` is how Python marks a module that cannot be imported.
        let Some(numpy) = numpy.filter(|m| !m.is_none()) else {
            return Ok(None);
        };
        let ndarray = numpy.getattr("ndarray")?;
        if class.is_subclass(&ndarray)? {
            return Ok(Some(numpy));
        }
    }
    Ok(None)
}

/// Whether `o` is an array of a class that a program derived from `Array`: like NumPy, its methods
/// and the ufuncs give arrays of that class. numers' own subclasses (masked arrays, `matrix`,
/// `recarray`, `memmap`) and classes derived from those see to their results themselves.
pub fn derived_class(o: &Obj<'_>) -> bool {
    !o.is_exact_instance_of::<PyArray>()
        && o.is_instance_of::<PyArray>()
        && !o.is_instance_of::<Memmap>()
        && !(o.get_type().hasattr(pyo3::intern!(o.py(), "_numers_own"))).unwrap_or(false)
}

/// `r`, a new result made from `slf`, as an array of the class of `slf` if that is a
/// [`derived_class`]; a scalar becomes one without axes.
pub fn kept(slf: &Bound<'_, PyArray>, r: Py<PyAny>) -> PyResult<Py<PyAny>> {
    if !derived_class(slf.as_any()) {
        return Ok(r);
    }
    let py = slf.py();
    let r = r.into_bound(py);
    let view = match r.cast::<PyArray>() {
        Ok(a) if !r.is_exact_instance_of::<PyArray>() => return Ok(a.clone().into_any().unbind()),
        Ok(a) => {
            let a = a.borrow();
            PyArray {
                base: a.base.as_ref().map(|b| b.clone_ref(py)),
                ..PyArray::new(a.inner.clone())
            }
        }
        Err(_) => PyArray::new(crate::convert::to_array(&r, None)?.0),
    };
    Ok(PyArray::of_kind(slf, slf.get_type().as_any(), &view)?.unbind())
}

/// [`kept`] for functions written in Python: each array of a tuple or list.
#[pyfunction]
pub fn _kept(slf: &Bound<'_, PyArray>, r: Obj<'_>) -> PyResult<Py<PyAny>> {
    let py = slf.py();
    if let Ok(t) = r.cast_exact::<PyTuple>() {
        let all = t
            .iter()
            .map(|r| _kept(slf, r))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, all)?.into_any().unbind());
    }
    if let Ok(l) = r.cast_exact::<pyo3::types::PyList>() {
        let all = l
            .iter()
            .map(|r| _kept(slf, r))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(pyo3::types::PyList::new(py, all)?.into_any().unbind());
    }
    kept(slf, r.unbind())
}

fn copied(slf: &Bound<'_, PyArray>, order: CopyOrder) -> PyResult<Py<PyAny>> {
    let (py, a) = (slf.py(), slf.borrow().inner.clone());
    let copy = guard_sized(py, "copy", a.len(), || a.try_copy_with(order))?;
    kept(slf, Py::new(py, PyArray::new(copy))?.into_any())
}

/// The operator of the ufunc `name`, whose results an operand may want to wrap.
fn operator(
    name: &str,
    a: &Obj<'_>,
    b: &Obj<'_>,
    plain: impl Fn(&Obj<'_>, &Obj<'_>) -> PyResult<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    if crate::ufunc::has_wrap(a) || crate::ufunc::has_wrap(b) {
        let ufunc = a.py().import("numers")?.getattr(name)?;
        return Ok(ufunc.call1((a, b))?.unbind());
    }
    plain(a, b)
}

/// A new array, as Python sees it: `out` if one was given, a numers scalar if 0-d, else an Array.
pub fn result(py: Python<'_>, a: Array, out: Option<Bound<'_, PyArray>>) -> PyResult<Py<PyAny>> {
    if let Some(out) = out {
        return Ok(out.into_any().unbind());
    }
    if a.ndim() == 0 {
        if !a.dtype().is_numeric() {
            return scalar::element_to_py(py, a, None);
        }
        let s = a
            .get_scalar(&[])
            .map_err(|e| crate::error::to_py(py, e, "item"))?;
        return scalar::to_py(py, s);
    }
    Ok(Py::new(py, PyArray::new(a))?.into_any())
}

fn ufunc_name(op: Ufunc) -> &'static str {
    op.name().to_str().expect("ufunc names are ASCII")
}

/// Calls the ufunc `op` on Python operands, NumPy's way: NEP 50 for Python numbers, the
/// `same_kind` rule for `out`, a numers scalar for a 0-d result. `None` if an operand is
/// nothing numers can take (operators then return `NotImplemented`).
pub fn ufunc(
    py: Python<'_>,
    op: Ufunc,
    args: &[&Bound<'_, PyAny>],
    out: Option<Bound<'_, PyArray>>,
) -> PyResult<Option<Py<PyAny>>> {
    ufunc_with(py, op, args, out, None, Casting::SameKind, None)
}

/// What a warning calls `name` of `ops`: NumPy's scalars have operators of their own, and all
/// other functions of scalars are the ufuncs.
pub fn called(name: &str, ops: &[Operand]) -> String {
    let operator = matches!(
        name,
        "add"
            | "subtract"
            | "multiply"
            | "divide"
            | "floor_divide"
            | "remainder"
            | "power"
            | "negative"
            | "absolute"
    );
    match operator && ops.iter().all(Operand::is_scalar) {
        true => format!("scalar {name}"),
        false => name.to_string(),
    }
}

/// [`ufunc`] with the keywords of a ufunc call: `where=`, `casting=` and `dtype=`.
pub fn ufunc_with(
    py: Python<'_>,
    op: Ufunc,
    args: &[&Bound<'_, PyAny>],
    out: Option<Bound<'_, PyArray>>,
    where_: Option<&Array>,
    casting: Casting,
    dtype: Option<DType>,
) -> PyResult<Option<Py<PyAny>>> {
    if out.is_none()
        && where_.is_none()
        && dtype.is_none()
        && !matches!(casting, Casting::No | Casting::Equiv)
        && let Some(r) = usual_call(py, op, args, casting)?
    {
        return Ok(Some(r));
    }
    crate::ufunc::text_as_is(args, casting)?;
    let mut ops = Vec::with_capacity(args.len());
    for (i, a) in args.iter().enumerate() {
        // `Operand::of` converts to native order, so what forbids that is checked first.
        if let Ok(x) = a.cast::<PyArray>() {
            let d = x.borrow().inner.dtype();
            if !numers::can_cast(d, d.native(), casting) {
                let which = format!("input {i}");
                let name = ufunc_name(op);
                return Err(crate::ufunc::cast_error(
                    name,
                    &which,
                    d,
                    d.native(),
                    casting,
                ));
            }
        }
        match Operand::of(a)? {
            Some(o) => ops.push(o),
            None => return Ok(None),
        }
    }
    let typed = |o: &Operand| matches!(o, Operand::Array(_) | Operand::Scalar(_));
    if matches!(casting, Casting::No | Casting::Equiv) && ops.iter().any(typed) {
        let inputs: Vec<Input<'_>> = ops.iter().map(|o| o.input(None)).collect();
        if let Some((run, _)) = op.types_inputs(&inputs) {
            crate::ufunc::python_as_is(&inputs, dtype.unwrap_or(run), casting)?;
        }
    }
    if !ops.iter().any(typed) {
        let ints = ops.len() == 2
            && dtype.is_none()
            && ops
                .iter()
                .all(|o| matches!(o, Operand::Int(_) | Operand::BigInt(_)));
        let long = ints
            && ops
                .iter()
                .any(|o| !matches!(o, Operand::Int(v) if i64::try_from(*v).is_ok()));
        if long && op.compares() {
            // Python ints compare exactly however large: as their order compares with 0.
            let order = args[0].compare(args[1])? as i64;
            ops = [order, 0].map(|v| Operand::Scalar(Scalar::I64(v))).into();
        } else {
            // NumPy takes the Python ints of a binary ufunc as `int64`, unless its loop is a
            // float one.
            let int64 = [Input::Scalar(Scalar::I64(0)); 2];
            if long
                && op
                    .types_inputs(&int64)
                    .is_some_and(|(run, _)| run.is_integer() || run == DType::Bool)
            {
                return Err(crate::scalar::too_big());
            }
            ops = ops.into_iter().map(Operand::strong).collect();
        }
    }
    let name = ufunc_name(op);
    let foreign = {
        let probe: Vec<Input<'_>> = ops.iter().map(|o| o.input(None)).collect();
        numers::element::is_foreign(&probe, dtype)
    };
    if foreign {
        let timed = ops.iter().any(|o| match o {
            Operand::Array(a) => a.dtype().is_time(),
            Operand::Scalar(s) => s.dtype().is_time(),
            _ => false,
        });
        if timed
            && numers::takes_integer_as_time(op)
            && ops.iter().any(|o| matches!(o, Operand::Int(_)))
        {
            deprecated(py, numers::GENERIC_TIMEDELTA)?;
        }
        let whole = |d: DType| d.is_integer() || d == DType::Bool;
        if timed
            && matches!(op, Ufunc::Add | Ufunc::Subtract)
            && ops.iter().any(|o| match o {
                Operand::Array(a) => whole(a.dtype().native()),
                Operand::Scalar(s) => whole(s.dtype()),
                _ => false,
            })
        {
            deprecated(py, numers::GENERIC_INTEGERS)?;
        }
        let quad = |o: &Operand| matches!(o, Operand::Array(a) if a.dtype() == DType::F128);
        if ops.iter().any(quad) {
            // Such a number is a float128 next to one.
            // ponytail: past 128 bits it went through float64; carry its digits if they matter.
            for o in &mut ops {
                let digits = match *o {
                    Operand::Int(v) if i64::try_from(v).is_err() => v.to_string(),
                    Operand::BigInt(v) => v.to_string(),
                    _ => continue,
                };
                let a = guard(py, name, || {
                    Array::from_strs(&[digits], &[])?.astype(DType::F128)
                })?;
                *o = Operand::Array(a);
            }
        }
        for o in &ops {
            if let Operand::BigInt(_) = *o {
                return Err(crate::scalar::too_big());
            }
            if let Operand::Int(v) = *o
                && i64::try_from(v).is_err()
            {
                return Err(PyOverflowError::new_err(format!(
                    "Python integer {v} out of bounds for int64"
                )));
            }
        }
        let inputs: Vec<Input<'_>> = ops.iter().map(|o| o.input(None)).collect();
        let out_arr = out.as_ref().map(|o| o.borrow().inner.clone());
        let done = guard(py, name, || match dtype {
            Some(d) => numers::ufunc::call_dtype(
                op,
                &inputs,
                d,
                out_arr.as_ref().map(shared_mut),
                where_,
                casting,
            ),
            None => numers::ufunc::call_inputs(
                op,
                &inputs,
                out_arr.as_ref().map(shared_mut),
                where_,
                casting,
            ),
        })
        .map_err(|e| out_shape_error(py, e, &ops, out_arr.as_ref()))?;
        return result(py, done.array, out).map(Some);
    }
    let probe: Vec<Input<'_>> = ops.iter().map(|o| o.input(None)).collect();
    let (run, res) = match (op.types_inputs(&probe), dtype) {
        (Some(types), _) => types,
        (None, Some(d)) => (d, d),
        // int64 with uint64: the core compares them exactly.
        (None, None) if op.compares() => (DType::I64, DType::Bool),
        (None, None) => return Err(no_loop(op, &ops)),
    };
    if let Some(d) = dtype {
        for (i, o) in ops.iter().enumerate() {
            let from = match o {
                Operand::Array(a) => a.dtype(),
                Operand::Scalar(s) => s.dtype(),
                _ => continue,
            };
            if let Operand::Array(a) = o
                && numers::can_cast(from, d, casting)
            {
                check_cast(py, a, d)?;
            }
            if !numers::can_cast(from, d, casting) {
                let which = match ops.len() {
                    1 => "input".to_string(),
                    _ => format!("input {i}"),
                };
                return Err(crate::ufunc::cast_error(name, &which, from, d, casting));
            }
        }
    }
    let mut run = dtype.unwrap_or(run);
    let mut dtype = dtype;
    for o in &mut ops {
        let beyond = match *o {
            Operand::Int(v) => (v > u64::MAX.into() || v < i64::MIN.into()).then_some(v as f64),
            Operand::BigInt(v) => Some(v),
            _ => None,
        };
        if let Some(v) = beyond {
            if run.is_integer() && op.compares() && dtype.is_none() {
                // Past every integer dtype: an infinity compares the same.
                *o = Operand::Float(f64::INFINITY.copysign(v));
                run = DType::F64;
                dtype = Some(run);
            } else if run.is_integer() {
                return Err(crate::scalar::too_big());
            } else if v.is_infinite() {
                return Err(PyOverflowError::new_err(
                    "int too large to convert to float",
                ));
            }
            continue;
        }
        if let Operand::Int(v) = *o
            && run.is_integer()
            && !run.holds_int(v)
        {
            if op.compares() && dtype.is_none() {
                run = numers::ufunc::compare_dtype(run, v);
                dtype = Some(run);
                continue;
            }
            return Err(PyOverflowError::new_err(format!(
                "Python integer {v} out of bounds for {}",
                run.name()
            )));
        }
    }
    // A Python number that does not fit the loop's float overflows when it is converted.
    if matches!(run, DType::F16 | DType::F32 | DType::C64) {
        for o in &ops {
            let v = match *o {
                Operand::Int(v) => Scalar::F64(v as f64),
                Operand::BigInt(v) | Operand::Float(v) => Scalar::F64(v),
                Operand::Complex(v) => Scalar::C128(v),
                _ => continue,
            };
            check_scalar_cast(py, v, run, true)?;
        }
    }
    let out_arr = out.as_ref().map(|o| o.borrow().inner.clone());
    if let Some(o) = &out_arr
        && numers::discards_imaginary(out_dtype(op, dtype, res), o.dtype())
        && casting == Casting::Unsafe
    {
        complex_warning(py)?;
    }
    if let Some(o) = &out_arr
        && !numers::can_cast(out_dtype(op, dtype, res), o.dtype(), casting)
    {
        let from = out_dtype(op, dtype, res);
        return Err(crate::ufunc::cast_error(
            name,
            "output",
            from,
            o.dtype(),
            casting,
        ));
    }
    let inputs: Vec<Input<'_>> = ops.iter().map(|o| o.input(Some(run))).collect();
    let what = called(name, &ops);
    let mut negative_power = false;
    let work = elements(ops.iter().filter_map(Operand::as_array).chain(&out_arr));
    let done = guard_sized(py, &what, work, || {
        let o = out_arr.as_ref();
        let done = match dtype {
            Some(d) => {
                numers::ufunc::call_dtype(op, &inputs, d, o.map(shared_mut), where_, casting)?
            }
            None => numers::ufunc::call_inputs(op, &inputs, o.map(shared_mut), where_, casting)?,
        };
        negative_power = done.failed && op == Ufunc::Power;
        if negative_power {
            return Err(numers::Error::InvalidValue);
        }
        Ok(done)
    });
    if negative_power {
        return Err(PyValueError::new_err(
            "Integers to negative integer powers are not allowed.",
        ));
    }
    let done = done.map_err(|e| out_shape_error(py, e, &ops, out_arr.as_ref()))?;
    result(py, done.array, out).map(Some)
}

/// `e`, or NumPy's error for an `out` that does not have the shape of `ops` together.
fn out_shape_error(py: Python<'_>, e: PyErr, ops: &[Operand], out: Option<&Array>) -> PyErr {
    let Some(out) = out.filter(|_| e.is_instance_of::<PyValueError>(py)) else {
        return e;
    };
    let shapes: Vec<&[usize]> = ops
        .iter()
        .filter_map(|x| x.as_array().map(Array::shape))
        .collect();
    match numers::layout::broadcast_many(&shapes) {
        Ok(all)
            if !numers::layout::broadcast_many(&[&all, out.shape()])
                .is_ok_and(|s| *s == *out.shape()) =>
        {
            crate::ufunc::outputs_error(&shapes, &[out.shape()])
        }
        _ => e,
    }
}

/// [`ufunc_with`] for the most usual calls, on a few numbers in arrays, in one array and a number
/// that its dtype holds, or of one number: straight from the operands, with nothing kept for calls
/// that need more. `None` for any other call.
pub(crate) fn usual_call(
    py: Python<'_>,
    op: Ufunc,
    args: &[&Bound<'_, PyAny>],
    casting: Casting,
) -> PyResult<Option<Py<PyAny>>> {
    fn array<'a>(a: &'a Bound<'_, PyAny>) -> Option<PyRef<'a, PyArray>> {
        let a = a.cast_exact::<PyArray>().ok()?.try_borrow().ok()?;
        (a.inner.dtype().is_numeric() && a.inner.dtype().is_native()).then_some(a)
    }
    let (a, b) = match args {
        [a] => (array(a), None),
        [a, b] => (array(a), array(b)),
        _ => return Ok(None),
    };
    let input = |i: usize, array: &'_ Option<PyRef<'_, PyArray>>| match array {
        Some(_) => None,
        None => scalar::plain(args[i]).ok().flatten(),
    };
    let numbers = [
        input(0, &a),
        if args.len() == 2 { input(1, &b) } else { None },
    ];
    let (first, second) = (
        a.as_ref().map(|a| Input::Array(&a.inner)).or(numbers[0]),
        b.as_ref().map(|b| Input::Array(&b.inner)).or(numbers[1]),
    );
    let inputs = match (first, second) {
        (Some(x), Some(y)) if a.is_some() || b.is_some() => [x, y],
        (Some(x @ (Input::Array(_) | Input::Scalar(_))), None) if args.len() == 1 => [x, x],
        (Some(Input::Float(v)), None) if args.len() == 1 => [Input::Scalar(Scalar::F64(v)); 2],
        _ => return Ok(None),
    };
    let inputs = &inputs[..args.len()];
    let work = elements([&a, &b].into_iter().flatten().map(|a| &a.inner));
    let Some((run, _)) = op.types_inputs(inputs).filter(|_| work < RELEASE_GIL) else {
        return Ok(None);
    };
    // What the general call checks: numbers that `run` cannot hold, and negative powers.
    let held = |n: &Option<Input<'_>>| match *n {
        Some(Input::Int(v)) => !run.is_integer() || run.holds_int(v.into()),
        _ => true,
    };
    let narrow = matches!(run, DType::F16 | DType::F32 | DType::C64);
    let weak = |n: &Option<Input<'_>>| matches!(n, Some(Input::Int(_) | Input::Float(_)));
    if narrow && numbers.iter().any(weak)
        || !numbers.iter().all(held)
        || op == Ufunc::Power && run.is_integer()
    {
        return Ok(None);
    }
    let done = guard_sized(py, ufunc_name(op), work, || {
        numers::ufunc::call_inputs(op, inputs, None, None, casting)
    })?;
    result(py, done.array, None).map(Some)
}

/// About how many elements arrays broadcast together have, never fewer than they do.
fn elements<'a>(arrays: impl Iterator<Item = &'a Array>) -> usize {
    let mut shape: Option<&[usize]> = None;
    arrays.filter(|a| a.len() != 1).fold(1, |n, a| {
        if shape == Some(a.shape()) {
            return n;
        }
        shape.get_or_insert(a.shape());
        n.saturating_mul(a.len())
    })
}

/// About how many elements `a[key]` touches: none if it is a view.
fn indexed(a: &Array, key: &[IndexItem]) -> usize {
    key.iter()
        .filter_map(|k| match k {
            IndexItem::BoolMask(i) | IndexItem::IntArray(i) => Some(i.len()),
            _ => None,
        })
        .max()
        .map_or(0, |n| {
            // An index replaces an axis, at least the shortest.
            let shortest = a.shape().iter().copied().min().unwrap_or(1).max(1);
            n.saturating_mul(a.len() / shortest)
        })
}

/// The result dtype of `op` run in `dtype` (comparisons give `bool` whatever the loop).
fn out_dtype(op: Ufunc, dtype: Option<DType>, res: DType) -> DType {
    match dtype {
        Some(d) if !op.compares() => d,
        _ => res,
    }
}

pub fn casting_name(c: Casting) -> &'static str {
    match c {
        Casting::No => "no",
        Casting::Equiv => "equiv",
        Casting::Safe => "safe",
        Casting::SameKind => "same_kind",
        _ => "unsafe",
    }
}

pub fn no_loop(op: Ufunc, ops: &[Operand]) -> PyErr {
    let is_bool = |o: &Operand| {
        matches!(o, Operand::Array(a) if a.dtype() == DType::Bool)
            || matches!(o, Operand::Scalar(s) if s.dtype() == DType::Bool)
    };
    if op == Ufunc::Negative && ops.iter().all(is_bool) {
        return PyTypeError::new_err(
            "The numpy boolean negative, the `-` operator, is not supported, use the `~` operator \
             or the logical_not function instead.",
        );
    }
    if op == Ufunc::Subtract && ops.iter().all(is_bool) {
        return PyTypeError::new_err(
            "numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the \
             `^` operator, or the logical_xor function instead.",
        );
    }
    PyTypeError::new_err(format!(
        "ufunc '{}' not supported for the input types, and the inputs could not be safely \
         coerced to any supported types according to the casting rule ''safe''",
        ufunc_name(op)
    ))
}

fn binary(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, op: Ufunc) -> PyResult<Py<PyAny>> {
    let py = a.py();
    if outranks(b, a)? {
        return Ok(py.NotImplemented());
    }
    if let Some(r) = handed_over(py, op, &[a, b])? {
        return Ok(r);
    }
    let r = ufunc(py, op, &[a, b], None)?;
    if r.is_none() && op.compares() && !b.is_none() && b.hasattr("__array__")? {
        crate::convert::to_array(b, None)?; // for the error it raises
    }
    Ok(r.unwrap_or_else(|| py.NotImplemented()))
}

/// NumPy's operators call the ufunc for an operand with an `__array_ufunc__` of its own, which
/// hands the call to it (NEP 13). `None` if no operand has one.
fn handed_over(
    py: Python<'_>,
    op: Ufunc,
    args: &[&Bound<'_, PyAny>],
) -> PyResult<Option<Py<PyAny>>> {
    let own = |a: &&Bound<'_, PyAny>| {
        crate::ufunc::own_ufunc(a).is_some_and(|f| !f.is_none()) || crate::ufunc::has_wrap(a)
    };
    if !args.iter().any(own) {
        return Ok(None);
    }
    let ufunc = py.import("numers")?.getattr(ufunc_name(op))?;
    Ok(Some(ufunc.call1(PyTuple::new(py, args)?)?.unbind()))
}

/// NumPy's operators leave an object that is no array to its own reflected operator where its
/// `__array_priority__` is higher than the array's and it has no `__array_ufunc__`.
fn outranks(b: &Bound<'_, PyAny>, a: &Bound<'_, PyAny>) -> PyResult<bool> {
    let number = b.is_exact_instance_of::<PyInt>() || b.is_exact_instance_of::<PyFloat>();
    if number || b.is_instance_of::<PyArray>() || b.get_type().hasattr("__array_ufunc__")? {
        return Ok(false);
    }
    let Some(theirs) = b.getattr_opt("__array_priority__")? else {
        return Ok(false);
    };
    Ok(theirs.extract::<f64>()? > a.getattr("__array_priority__")?.extract::<f64>()?)
}

/// `a == b` and `a != b`: where the ufunc has no loop for the two (a string and a number, say),
/// or `b` is an object numers cannot take (`None`), NumPy's operators say all unequal.
fn equality(a: &Bound<'_, PyArray>, b: &Bound<'_, PyAny>, op: Ufunc) -> PyResult<Py<PyAny>> {
    let a = a.as_any();
    let py = a.py();
    let shape = |x| crate::convert::to_array(x, None).map(|(x, _)| x.shape().to_vec());
    let variable = |x| crate::convert::to_array(x, None).is_ok_and(|(x, _)| x.dtype().is_vstring());
    let e = match binary(a, b, op) {
        // Two `StringDType`s with different `na_object`s: NumPy raises, not "unequal".
        Err(e) if e.is_instance_of::<PyTypeError>(py) && variable(a) && variable(b) => {
            return Err(e);
        }
        // So is what the other operand raises when it is read or computed with.
        Err(e) if [a, b].iter().any(|x| crate::ufunc::own_ufunc(x).is_some()) => return Err(e),
        Err(e) if e.is_instance_of::<PyTypeError>(py) => e,
        // An object without its own `==` is an object scalar to NumPy, equal to no element.
        Ok(r) if r.is(py.NotImplemented()) && plain_object(b)? && !outranks(b, a)? => {
            if b.hasattr("__array__")? {
                crate::convert::to_array(b, None)?; // for the error it raises
            }
            let r = numers::ufunc::unequal_operands(op, &shape(a)?, &[])
                .map_err(|e| crate::error::to_py(py, e, ufunc_name(op)))?;
            return result(py, r, None);
        }
        r => return r,
    };
    let (Ok(x), Ok(y)) = (shape(a), shape(b)) else {
        return Err(e);
    };
    let r = numers::ufunc::unequal_operands(op, &x, &y)
        .map_err(|e| crate::error::to_py(py, e, ufunc_name(op)))?;
    crate::ufunc::wrap_result(&[a, b], result(py, r, None)?)
}

/// Whether `x` is `None` or an object whose `==` is `object`'s, which only knows itself.
fn plain_object(x: &Bound<'_, PyAny>) -> PyResult<bool> {
    let eq = x.get_type().getattr("__eq__")?;
    let base = x
        .py()
        .import("builtins")?
        .getattr("object")?
        .getattr("__eq__")?;
    Ok(x.is_none() || eq.is(&base))
}

/// `==` and `!=` of records and raw bytes, which have no ufunc loops; `None` for other arrays.
fn compare_records(
    slf: &Bound<'_, PyArray>,
    other: &Obj<'_>,
    not: bool,
) -> PyResult<Option<Py<PyAny>>> {
    let py = slf.py();
    let a = slf.borrow().inner.clone();
    let void = |d: DType| d.kind_char() == 'V';
    let other_void = other
        .cast::<PyArray>()
        .is_ok_and(|b| void(b.borrow().inner.dtype()));
    if !void(a.dtype()) && !other_void {
        return Ok(None);
    }
    let op = if not { Ufunc::NotEqual } else { Ufunc::Equal };
    if crate::ufunc::own_ufunc(other).is_some_and(|f| !f.is_none())
        && let Some(r) = handed_over(py, op, &[slf.as_any(), other])?
    {
        return Ok(Some(r));
    }
    // It has the comparison of its own, by either of NumPy's ways to say so.
    if crate::ufunc::own_ufunc(other).is_some_and(|f| f.is_none()) || outranks(other, slf.as_any())?
    {
        return Ok(Some(py.NotImplemented()));
    }
    let b = crate::convert::to_array(other, None).map_err(|_| {
        PyTypeError::new_err("Cannot compare structured or void to non-void arrays.")
    })?;
    let r = guard(py, "equal", || numers::structured::compare(&a, &b.0, not))?;
    crate::ufunc::wrap_result(&[slf.as_any(), other], result(py, r, None)?).map(Some)
}

fn unary(a: &Bound<'_, PyAny>, op: Ufunc) -> PyResult<Py<PyAny>> {
    let py = a.py();
    if crate::ufunc::has_wrap(a)
        && let Some(r) = handed_over(py, op, &[a])?
    {
        return Ok(r);
    }
    Ok(ufunc(py, op, &[a], None)?.unwrap_or_else(|| py.NotImplemented()))
}

/// The ufunc NumPy's `a ** b` calls in place of `power` when `a` is a float or complex array and
/// `b` is exactly the Python int 2 or -1 or the Python float 0.5 (NumPy's `fast_scalar_power`): the
/// result is the same, but the warnings name that ufunc, and it is faster.
fn fast_scalar_power(a: &Bound<'_, PyArray>, b: &Bound<'_, PyAny>) -> Option<Ufunc> {
    let op = if b.is_exact_instance_of::<pyo3::types::PyInt>() {
        match b.extract::<i64>().ok()? {
            2 => Ufunc::Square,
            -1 => Ufunc::Reciprocal,
            _ => return None,
        }
    } else if b.is_exact_instance_of::<pyo3::types::PyFloat>() && b.extract::<f64>().ok()? == 0.5 {
        Ufunc::Sqrt
    } else {
        return None;
    };
    let dtype = a.borrow().inner.dtype();
    // For records it is only the name in NumPy's error.
    let square = matches!(op, Ufunc::Square) && dtype.fields().is_some();
    (dtype.is_float() || dtype.is_complex() || square).then_some(op)
}

fn inplace(slf: &Bound<'_, PyArray>, other: &Bound<'_, PyAny>, op: Ufunc) -> PyResult<()> {
    // The data of a masked array: the result stays in the memory of `slf`, which has no mask.
    let plain = match other.cast::<PyArray>() {
        Ok(a) if !other.is_exact_instance_of::<PyArray>() => {
            Some(Bound::new(slf.py(), PyArray::new(a.borrow().inner.clone()))?.into_any())
        }
        _ => None,
    };
    let other = plain.as_ref().unwrap_or(other);
    if crate::ufunc::overridden_inplace(ufunc_name(op), slf.as_any(), other)? {
        return Ok(());
    }
    let done = ufunc(slf.py(), op, &[slf.as_any(), other], Some(slf.clone()))?;
    done.map(drop).ok_or_else(|| {
        PyTypeError::new_err(format!(
            "unsupported operand type for {}: {}",
            ufunc_name(op),
            crate::error::repr(&other.get_type().into_any())
        ))
    })
}

/// `numers._ufunc("add", a, b)`: the ufuncs by NumPy name, for the scalar types.
#[pyfunction]
#[pyo3(signature = (name, *args))]
pub fn _ufunc(py: Python<'_>, name: &str, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
    let op = Ufunc::ALL
        .iter()
        .copied()
        .find(|u| ufunc_name(*u) == name)
        .ok_or_else(|| PyValueError::new_err(format!("no ufunc {name}")))?;
    let args: Vec<Bound<'_, PyAny>> = args.iter().collect();
    let refs: Vec<&Bound<'_, PyAny>> = args.iter().collect();
    if let Some(r) = handed_over(py, op, &refs)? {
        return Ok(r);
    }
    let r = ufunc(py, op, &refs, None)?.unwrap_or_else(|| py.NotImplemented());
    scalar_overflow(py, op, &refs, r.bind(py))?;
    Ok(r)
}

/// NumPy's scalar operators warn when integer arithmetic wraps around; its ufuncs do not.
fn scalar_overflow(
    py: Python<'_>,
    op: Ufunc,
    args: &[&Bound<'_, PyAny>],
    r: &Bound<'_, PyAny>,
) -> PyResult<()> {
    use Ufunc::{Absolute, Add, Multiply, Negative, Subtract};
    if !matches!(op, Add | Subtract | Multiply | Negative | Absolute) {
        return Ok(());
    }
    let Some(dtype) = scalar::infer(r)?.map(Scalar::dtype) else {
        return Ok(());
    };
    if !dtype.is_integer() {
        return Ok(());
    }
    let mut values = [0i128; 2];
    for (slot, a) in values.iter_mut().zip(args) {
        *slot = match Operand::of(a)? {
            Some(Operand::Int(v)) => v,
            Some(Operand::Scalar(Scalar::U64(v))) => v.into(),
            Some(Operand::Scalar(s)) => s.to_i64().unwrap_or(0).into(),
            _ => return Ok(()),
        };
    }
    if numers::scalar_overflows(op, values[0], values[1], dtype) {
        let what = format!("scalar {}", ufunc_name(op));
        guard(py, &what, || {
            numers::report_fp(numers::FpFlags::OVER, "scalar")
        })?;
    }
    Ok(())
}

/// `a @ b`.
#[pyfunction]
pub fn _matmul(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let py = a.py();
    let (Some(x), Some(y)) = (Operand::of(a)?, Operand::of(b)?) else {
        return Ok(py.NotImplemented());
    };
    let (x, y) = (x.to_array()?, y.to_array()?);
    if [&x, &y]
        .iter()
        .any(|v| !v.dtype().is_numeric() && v.dtype() != DType::F128)
    {
        return Err(PyTypeError::new_err(format!(
            "ufunc 'matmul' did not contain a loop with signature matching types ({}, {}) -> None",
            x.dtype(),
            y.dtype()
        )));
    }
    for (i, v) in [&x, &y].into_iter().enumerate() {
        if v.ndim() == 0 {
            return Err(PyValueError::new_err(format!(
                "matmul: Input operand {i} does not have enough dimensions (has 0, gufunc core \
                 with signature (n?,k),(k,m?)->(n?,m?) requires 1)"
            )));
        }
    }
    let columns = y.shape().get(1..).map_or(1, |s| s.iter().product());
    let r = guard_sized(py, "matmul", x.len().saturating_mul(columns), || {
        numers::linalg::matmul(&x, &y).or_else(|e| match e {
            // The ufunc's error names the dimensions that differ.
            numers::Error::ShapeMismatch => Gufunc::Matmul.call(&x, &y, Default::default()),
            e => Err(e),
        })
    })?;
    result(py, r, None)
}

/// `divmod(a, b)`: `(a // b, a % b)` in one pass.
#[pyfunction]
pub fn _divmod(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    use numers::ufunc::Arg;
    let py = a.py();
    let (Some(x), Some(y)) = (Operand::of(a)?, Operand::of(b)?) else {
        return Ok(py.NotImplemented());
    };
    let what = if x.is_scalar() && y.is_scalar() {
        "scalar divmod"
    } else {
        "divmod"
    };
    let ops = [x, y];
    let held: Vec<Array> = ops.iter().map(Operand::to_array).collect::<PyResult<_>>()?;
    let args: Vec<Arg<'_>> = ops
        .iter()
        .zip(&held)
        .map(|(o, a)| match *o {
            Operand::Int(v) if i64::try_from(v).is_ok() => Arg::Int(v as i64),
            Operand::Float(v) => Arg::Float(v),
            _ => Arg::Array(a),
        })
        .collect();
    let (q, r, _) = guard(py, what, || numers::ufunc::divmod(&args, None))
        .map_err(|e| crate::ufunc::no_divmod(py, e))?;
    Ok(
        PyTuple::new(py, [result(py, q, None)?, result(py, r, None)?])?
            .into_any()
            .unbind(),
    )
}

/// `axis=` of a reduction: `None`, an int or a tuple of ints.
pub fn axes_of(axis: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<isize>>> {
    match axis {
        None => Ok(None),
        Some(a) if a.is_none() => Ok(None),
        Some(a) if a.is_instance_of::<PyBool>() => whole(a).map(|i| Some(vec![i])),
        Some(a) => match a.extract::<isize>() {
            Ok(i) => Ok(Some(vec![i])),
            Err(_) => Ok(Some(whole_list(a)?)),
        },
    }
}

/// [`axes_of`] for a reduction of an array with `ndim` axes. A 0-d array takes the integer axes 0 and -1,
/// but no tuple with an axis in it; with `strict` it takes no axis at all.
pub fn reduction_axes(
    py: Python<'_>,
    axis: Option<&Bound<'_, PyAny>>,
    ndim: usize,
    strict: bool,
) -> PyResult<Option<Vec<isize>>> {
    let axes = axes_of(axis)?;
    if ndim == 0
        && let Some(&[first, ..]) = axes.as_deref()
        && (strict || axis.is_some_and(|a| a.extract::<isize>().is_err()))
    {
        numers::resolve_axis(first, ndim).map_err(|e| crate::error::to_py(py, e, "axis"))?;
    }
    Ok(axes)
}

/// Shape arguments given as `f(2, 3)` or `f((2, 3))`.
fn dims_of(args: &Bound<'_, PyTuple>) -> PyResult<Vec<i64>> {
    match args.len() {
        1 => {
            let a = args.get_item(0)?;
            if let Ok(t) = a.cast::<PyTuple>() {
                return t.iter().map(|n| whole(&n)).collect();
            }
            if a.is_instance_of::<PyBool>() {
                return whole(&a).map(|n| vec![n]);
            }
            a.extract::<i64>()
                .map(|n| vec![n])
                .or_else(|_| whole_list(&a))
        }
        _ => args.iter().map(|n| whole(&n)).collect(),
    }
}

fn memory_order(a: &Array, order: CopyOrder) -> Order {
    match order {
        CopyOrder::F => Order::F,
        CopyOrder::A if a.is_f_contiguous() && !a.is_c_contiguous() => Order::F,
        _ => Order::C,
    }
}

/// `a[key]` where `key` is a Python `int` (or a tuple of one per axis) inside the bounds and `a`
/// holds numbers or times, without the general key: the common `a[i]` and `a[i, j]`. `None`
/// for anything else, which takes the general path (and its errors).
fn int_element(a: &Array, key: &Bound<'_, PyAny>) -> Option<Scalar> {
    let dtype = a.dtype();
    if !(dtype.is_numeric() || dtype.is_time()) {
        return None;
    }
    let at = |k: &Bound<'_, PyAny>, len: usize| -> Option<usize> {
        if !k.is_exact_instance_of::<PyInt>() {
            return None;
        }
        let i = k.extract::<isize>().ok()?;
        let i = if i < 0 {
            i.checked_add_unsigned(len)?
        } else {
            i
        };
        usize::try_from(i).ok().filter(|&i| i < len)
    };
    let shape = a.shape();
    let mut index = [0usize; 4];
    match shape.len() {
        1 => index[0] = at(key, shape[0])?,
        n @ 2..=4 => {
            let t = key.cast_exact::<PyTuple>().ok()?;
            if t.len() != n {
                return None;
            }
            for (d, k) in t.iter().enumerate() {
                index[d] = at(&k, shape[d])?;
            }
        }
        _ => return None,
    }
    a.get_scalar(&index[..shape.len()]).ok()
}

/// The names of a field key: `'x'` or `['x', 'y']`. `None` for other keys, or for an array
/// without fields; a `KeyError` for a name in a list that is no field, as in NumPy.
fn field_names(a: &Array, key: &Bound<'_, PyAny>) -> PyResult<Option<(Vec<String>, bool)>> {
    let Some(layout) = a.dtype().fields() else {
        return Ok(None);
    };
    if let Ok(s) = key.cast::<PyString>() {
        return Ok(Some((vec![s.to_str()?.into()], true)));
    }
    let Ok(l) = key.cast::<PyList>() else {
        return Ok(None);
    };
    if l.is_empty() || !l.iter().all(|k| k.is_instance_of::<PyString>()) {
        return Ok(None);
    }
    let names: Vec<String> = l.extract()?;
    // A list takes names only, no titles, as in NumPy.
    let known = |n: &String| layout.fields().iter().any(|f| f.name == *n);
    if let Some(bad) = names.iter().find(|n| !known(n)) {
        return Err(PyKeyError::new_err(bad.clone()));
    }
    Ok(Some((names, false)))
}

/// `a['x']` or `a[['x', 'y']]`.
fn field_view(py: Python<'_>, a: &Array, names: &[String], one: bool) -> PyResult<Array> {
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    guard(py, "getitem", || {
        if one {
            numers::structured::linked_field(a, refs[0])
        } else {
            numers::structured::select_fields(a, &refs)
        }
    })
}

// The operators, one ufunc each (`#[pymethods]` cannot come out of `macro_rules!`).
#[pymethods]
impl PyArray {
    fn __add__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::Add)
    }

    /// `operator.concat`, which would add.
    fn __concat__(&self, _other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        Err(PyTypeError::new_err(
            "Concatenation operation is not implemented for NumPy arrays, use np.concatenate() \
             instead. Please do not rely on this error; it may not be given on all Python \
             implementations.",
        ))
    }

    fn __radd__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::Add)
    }

    fn __iadd__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::Add)
    }

    fn __sub__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::Subtract)
    }

    fn __rsub__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::Subtract)
    }

    fn __isub__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::Subtract)
    }

    fn __mul__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::Multiply)
    }

    fn __rmul__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::Multiply)
    }

    fn __imul__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::Multiply)
    }

    fn __truediv__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::Divide)
    }

    fn __rtruediv__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::Divide)
    }

    fn __itruediv__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::Divide)
    }

    fn __floordiv__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::FloorDivide)
    }

    fn __rfloordiv__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::FloorDivide)
    }

    fn __ifloordiv__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::FloorDivide)
    }

    fn __mod__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::Remainder)
    }

    fn __rmod__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::Remainder)
    }

    fn __imod__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::Remainder)
    }

    fn __lshift__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::LeftShift)
    }

    fn __rlshift__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::LeftShift)
    }

    fn __ilshift__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::LeftShift)
    }

    fn __rshift__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::RightShift)
    }

    fn __rrshift__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::RightShift)
    }

    fn __irshift__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::RightShift)
    }

    fn __and__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::BitwiseAnd)
    }

    fn __rand__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::BitwiseAnd)
    }

    fn __iand__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::BitwiseAnd)
    }

    fn __or__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::BitwiseOr)
    }

    fn __ror__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::BitwiseOr)
    }

    fn __ior__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::BitwiseOr)
    }

    fn __xor__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::BitwiseXor)
    }

    fn __rxor__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(other, slf.as_any(), Ufunc::BitwiseXor)
    }

    fn __ixor__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<()> {
        inplace(slf, other, Ufunc::BitwiseXor)
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        if let Some(r) = compare_records(slf, other, false)? {
            return Ok(r);
        }
        equality(slf, other, Ufunc::Equal)
    }

    fn __ne__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        if let Some(r) = compare_records(slf, other, true)? {
            return Ok(r);
        }
        equality(slf, other, Ufunc::NotEqual)
    }

    fn __lt__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::Less)
    }

    fn __le__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::LessEqual)
    }

    fn __gt__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::Greater)
    }

    fn __ge__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        binary(slf.as_any(), other, Ufunc::GreaterEqual)
    }

    fn __neg__(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        unary(slf.as_any(), Ufunc::Negative)
    }

    fn __pos__(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        unary(slf.as_any(), Ufunc::Positive)
    }

    fn __abs__(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        unary(slf.as_any(), Ufunc::Absolute)
    }

    fn __invert__(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        unary(slf.as_any(), Ufunc::Invert)
    }

    fn __pow__(slf: &Bound<'_, Self>, other: &Obj<'_>, modulo: &Obj<'_>) -> PyResult<Py<PyAny>> {
        if !modulo.is_none() {
            return Ok(slf.py().NotImplemented());
        }
        if let Some(op) = fast_scalar_power(slf, other) {
            return unary(slf.as_any(), op);
        }
        binary(slf.as_any(), other, Ufunc::Power)
    }

    fn __rpow__(slf: &Bound<'_, Self>, other: &Obj<'_>, modulo: &Obj<'_>) -> PyResult<Py<PyAny>> {
        if !modulo.is_none() {
            return Ok(slf.py().NotImplemented());
        }
        binary(other, slf.as_any(), Ufunc::Power)
    }

    fn __ipow__(slf: &Bound<'_, Self>, other: &Obj<'_>, _modulo: &Obj<'_>) -> PyResult<()> {
        if let Some(op) = fast_scalar_power(slf, other) {
            ufunc(slf.py(), op, &[slf.as_any()], Some(slf.clone()))?;
            return Ok(());
        }
        inplace(slf, other, Ufunc::Power)
    }

    fn __matmul__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        if outranks(other, slf.as_any())? {
            return Ok(slf.py().NotImplemented());
        }
        operator("matmul", slf.as_any(), other, _matmul)
    }

    fn __rmatmul__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        operator("matmul", other, slf.as_any(), _matmul)
    }

    fn __divmod__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        if outranks(other, slf.as_any())? {
            return Ok(slf.py().NotImplemented());
        }
        operator("divmod", slf.as_any(), other, _divmod)
    }

    fn __rdivmod__(slf: &Bound<'_, Self>, other: &Obj<'_>) -> PyResult<Py<PyAny>> {
        operator("divmod", other, slf.as_any(), _divmod)
    }
}

#[pymethods]
impl PyArray {
    /// `numers.Array(shape, dtype=float, order='C')`: a new array of zeros, like `numpy.ndarray`.
    /// With `buffer`, an array on its memory from byte `offset` (C or `strides` layout).
    #[new]
    #[pyo3(signature = (shape, dtype=None, buffer=None, offset=0, strides=None, order="C"))]
    fn py_new(
        py: Python<'_>,
        shape: &Bound<'_, PyAny>,
        dtype: Option<&Bound<'_, PyAny>>,
        buffer: Option<&Bound<'_, PyAny>>,
        offset: isize,
        #[pyo3(from_py_with = sized)] strides: Option<Vec<isize>>,
        order: &str,
    ) -> PyResult<Self> {
        let Some(buffer) = buffer.filter(|b| !b.is_none()) else {
            // Unlike `empty`, the constructor keeps strings of no width.
            if let Some(d) = dtype.and_then(|d| Some(d.cast::<PyDType>().ok()?.get().0))
                && matches!(d, DType::Str(0) | DType::Bytes(0))
            {
                let (shape, _, order) = crate::convert::described(shape, dtype, order)?;
                let a = guard(py, "ndarray", || Array::zeros(d, &shape, order))?;
                return Ok(PyArray::new(a));
            }
            let a = crate::convert::empty(py, shape, dtype, order, None, None)?;
            let a = a.bind(py).cast::<PyArray>()?.borrow().inner.clone();
            return Ok(PyArray::new(a));
        };
        // Not an array of its own first: a view can be far larger than memory.
        let (shape, dtype, order) = crate::convert::described(shape, dtype, order)?;
        numers::memory::addressable(&shape, dtype.size())
            .map_err(|e| crate::error::to_py(py, e, "ndarray"))?;
        // An array itself, as a time dtype has no buffer format.
        let raw = match buffer.cast::<PyArray>() {
            Ok(a) => a.borrow().inner.clone(),
            Err(_) => crate::ffi::from_buffer(buffer)?
                .ok_or_else(|| PyTypeError::new_err("buffer must support the buffer protocol"))?,
        };
        if !raw.is_c_contiguous() {
            return Err(PyValueError::new_err("buffer is not contiguous"));
        }
        let strides = match strides {
            Some(s) => s,
            None => numers::layout::contiguous_strides(&shape, dtype.size(), order)
                .map_err(|e| crate::error::to_py(py, e, "ndarray"))?
                .to_vec(),
        };
        let inner = guard(py, "ndarray", || {
            let bytes = raw.view_with_dtype(DType::U8, 0, &[raw.nbytes()], &[1])?;
            bytes.view_with_dtype(dtype, offset, &shape, &strides)
        })
        .map_err(|_| PyTypeError::new_err("buffer is too small for requested array"))?;
        Ok(PyArray {
            inner,
            base: Some(buffer.clone().unbind()),
        })
    }

    /// `ndarray[tuple[int, int], dtype[float64]]` in annotations.
    #[classmethod]
    fn __class_getitem__<'py>(
        cls: &Bound<'py, PyType>,
        item: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyGenericAlias>> {
        PyGenericAlias::new(cls.py(), cls.as_any(), item)
    }

    /// The tuple of the array's dimensions.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.shape.html
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape())
    }

    #[setter(shape)]
    fn set_shape(&mut self, py: Python<'_>, shape: &Bound<'_, PyAny>) -> PyResult<()> {
        // As NumPy, which warns before it looks at the shape.
        let msg = c"Setting the shape on a NumPy array has been deprecated in NumPy 2.5.\nAs an \
            alternative, you can create a new view using np.reshape (with copy=False if needed).";
        PyErr::warn(
            py,
            &py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
            msg,
            1,
        )?;
        self._set_shape(shape)
    }

    /// Sets the shape in place, for `__array_finalize__` of a subclass.
    fn _set_shape(&mut self, shape: &Bound<'_, PyAny>) -> PyResult<()> {
        let dims: Vec<i64> = shape
            .extract::<i64>()
            .map(|n| vec![n])
            .or_else(|_| sized(shape))?;
        let a = &self.inner;
        let reshaped = numers::shape::resolve_shape(&dims, a.len())
            .and_then(|s| numers::shape::reshape(a, &s, Order::C, Some(false)));
        let Ok(reshaped) = reshaped else {
            return Err(PyAttributeError::new_err(
                "Incompatible shape for in-place modification. Use `.reshape()` to make a copy \
                 with the desired shape.",
            ));
        };
        self.inner = reshaped;
        Ok(())
    }

    /// The number of dimensions.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.ndim.html
    #[getter]
    fn ndim(&self) -> usize {
        self.inner.ndim()
    }

    /// The number of elements.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.size.html
    #[getter]
    fn size(&self) -> usize {
        self.inner.len()
    }

    /// The data type of the elements.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.dtype.html
    #[getter]
    fn dtype(&self, py: Python<'_>) -> PyResult<Py<PyDType>> {
        crate::dtype::shared(py, self.inner.dtype())
    }

    /// The length of one element in bytes.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.itemsize.html
    #[getter]
    fn itemsize(&self) -> usize {
        self.inner.itemsize()
    }

    /// The bytes all the elements take.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.nbytes.html
    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.nbytes()
    }

    /// The bytes to step in each dimension.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html
    #[getter]
    fn strides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.strides())
    }

    /// The transposed array.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.T.html
    #[getter(T)]
    fn t(slf: &Bound<'_, Self>) -> PyResult<Py<PyArray>> {
        let t = slf.borrow().inner.t();
        Self::wrap_view(slf, t)
    }

    /// The array with its last two axes transposed.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.mT.html
    #[getter(mT)]
    fn m_t(slf: &Bound<'_, Self>) -> PyResult<Py<PyArray>> {
        let a = slf.borrow().inner.clone();
        if a.ndim() < 2 {
            return Err(PyValueError::new_err(
                "matrix transpose with ndim < 2 is undefined",
            ));
        }
        Self::wrap_view(slf, guard_view(slf.py(), "mT", || a.m_t())?)
    }

    /// The object whose memory this array uses, or None.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.base.html
    #[getter]
    fn base(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.base.as_ref().map(|b| b.clone_ref(py))
    }

    /// The memory layout flags of the array.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flags.html
    #[getter]
    fn flags(slf: &Bound<'_, Self>) -> Flags {
        Flags(slf.clone().unbind())
    }

    /// The real part of the array.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.real.html
    #[getter]
    fn real(slf: &Bound<'_, Self>) -> PyResult<Py<PyArray>> {
        let a = slf.borrow().inner.clone();
        // As in NumPy, an array that is not complex is its own real part.
        if !a.dtype().native().is_complex() {
            return Ok(slf.clone().unbind());
        }
        Self::part(
            slf,
            guard_view(slf.py(), "real", || numers::complex::real(&a))?,
        )
    }

    /// The imaginary part of the array.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.imag.html
    #[getter]
    fn imag(slf: &Bound<'_, Self>) -> PyResult<Py<PyArray>> {
        let a = slf.borrow().inner.clone();
        Self::part(
            slf,
            guard_view(slf.py(), "imag", || numers::complex::imag(&a))?,
        )
    }

    /// A memoryview of the array's data.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.data.html
    #[getter]
    fn data<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyMemoryView>> {
        PyMemoryView::from(slf.as_any())
    }

    fn __len__(&self) -> PyResult<usize> {
        match self.inner.shape().first() {
            Some(&n) => Ok(n),
            None => Err(PyTypeError::new_err("len() of unsized object")),
        }
    }

    fn __iter__(slf: &Bound<'_, Self>) -> PyResult<ArrayIter> {
        let n = slf
            .borrow()
            .__len__()
            .map_err(|_| PyTypeError::new_err("iteration over a 0-d array"))?;
        let a = slf.borrow().inner.clone();
        // The elements themselves, without an index object each.
        let flat = (a.ndim() == 1 && (a.dtype().is_numeric() || a.dtype().is_time())).then_some(a);
        Ok(ArrayIter {
            array: slf.clone().unbind(),
            flat,
            at: 0,
            n,
        })
    }

    fn __getitem__(slf: &Bound<'_, Self>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let a = slf.borrow().inner.clone();
        if let Some(s) = int_element(&a, key) {
            return scalar::to_py(py, s);
        }
        if let Some((names, one)) = field_names(&a, key)? {
            let v = field_view(py, &a, &names, one)?;
            if v.shares_storage(&a) {
                return Ok(Self::wrap_view(slf, v)?.into_any());
            }
            return kept(slf, Py::new(py, PyArray::new(v))?.into_any());
        }
        let (one, several);
        let key: &[IndexItem] = match key.cast::<PyTuple>() {
            Ok(_) => {
                several = index_key(key)?;
                &several
            }
            Err(_) => {
                one = [crate::convert::index_item(key)?];
                &one
            }
        };
        let arrays = |k: &IndexItem| matches!(k, IndexItem::BoolMask(_) | IndexItem::IntArray(_));
        let got = match key.iter().any(arrays) {
            true => guard_sized(py, "getitem", indexed(&a, key), || a.get(key))?,
            false => guard_view(py, "getitem", || a.get(key))?,
        };
        match got {
            IndexOutput::Scalar(s) => scalar::to_py(py, s),
            IndexOutput::Element(e) => scalar::element_to_py(py, e, Some(slf)),
            IndexOutput::Array(r) => Ok(Self::wrap_view(slf, r)?.into_any()),
        }
    }

    fn __delitem__(&self, _key: &Bound<'_, PyAny>) -> PyResult<()> {
        Err(PyValueError::new_err("cannot delete array elements"))
    }

    fn __setitem__(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if let Some((names, one)) = field_names(&self.inner, key)? {
            if one && let Some(f) = self.inner.dtype().fields().and_then(|l| l.field(&names[0])) {
                let v = crate::convert::to_array(value, Some(f.dtype))?.0;
                let a = &self.inner;
                guard(py, "setitem", || {
                    numers::structured::set_field(shared_mut(a), &names[0], &v)
                })?;
            } else {
                let view = field_view(py, &self.inner, &names, one)?;
                crate::convert::set(py, &view, &[], value)?;
            }
            return Ok(());
        }
        crate::convert::set(py, &self.inner, &index_key(key)?, value)
    }

    fn __contains__(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        let py = slf.py();
        let eq = binary(slf.as_any(), value, Ufunc::Equal)?;
        match eq.bind(py).cast::<PyArray>() {
            Ok(eq) => {
                let eq = eq.borrow().inner.clone();
                let any = guard(py, "any", || {
                    numers::reduce::reduce(&eq, Reduction::Any, None, false, 0)?.get_scalar(&[])
                })?;
                Ok(any.to_bool())
            }
            Err(_) => eq.bind(py).is_truthy(),
        }
    }

    fn __bool__(&self) -> PyResult<bool> {
        let dtype = self.inner.dtype().native();
        match self.inner.len() {
            1 if !dtype.is_numeric() && !dtype.is_time() => match self.first()? {
                Element::Str(s) => Ok(!s.is_empty()),
                Element::Bytes(b) => Ok(!b.is_empty()),
                Element::Record(r) if r.dtype().fields().is_none() => {
                    Ok(r.element_bytes().concat().iter().any(|&b| b != 0))
                }
                _ => Err(PyNotImplementedError::new_err(
                    "numers does not support the truth value of records yet",
                )),
            },
            1 => Ok(self
                .inner
                .item_flat(0)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .to_bool()),
            0 => Err(PyValueError::new_err(
                "The truth value of an empty array is ambiguous. Use `array.size > 0` to check \
                 that an array is not empty.",
            )),
            _ => Err(PyValueError::new_err(
                "The truth value of an array with more than one element is ambiguous. Use a.any() \
                 or a.all()",
            )),
        }
    }

    fn __int__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.convert(py, "int")
    }

    fn __float__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.convert(py, "float")
    }

    fn __complex__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.convert(py, "complex")
    }

    fn __index__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.inner.ndim() != 0 || !self.inner.dtype().native().is_integer() {
            return Err(PyTypeError::new_err(
                "only integer scalar arrays can be converted to a scalar index",
            ));
        }
        self.item0(py)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        if let Some(text) = crate::options::override_repr(slf.as_any())? {
            return Ok(text);
        }
        let a = slf.borrow().inner.clone();
        crate::options::printable(&a)?;
        // As NumPy, a subclass prints under its own name.
        let kind = slf.get_type().name()?;
        let name = match slf.is_exact_instance_of::<PyArray>() {
            true => "array",
            false => kind.to_str()?,
        };
        let text = numers::array_repr_named(&a, name, &numers::get_printoptions());
        crate::options::printed(text)
    }

    fn __str__(&self) -> PyResult<String> {
        crate::options::array_text(&self.inner)
    }

    fn __format__(&self, py: Python<'_>, spec: &str) -> PyResult<String> {
        if self.inner.ndim() == 0 {
            return self
                .item0(py)?
                .call_method1("__format__", (spec,))?
                .extract();
        }
        if spec.is_empty() {
            return self.__str__();
        }
        Err(PyTypeError::new_err(
            "unsupported format string passed to numers.Array.__format__",
        ))
    }

    /// A copy of the array cast to the given dtype.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.astype.html
    #[pyo3(signature = (dtype, order="K", casting="unsafe", subok=true, copy=Some(true)))]
    fn astype(
        slf: &Bound<'_, Self>,
        dtype: &Bound<'_, PyAny>,
        order: &str,
        casting: &str,
        #[pyo3(from_py_with = crate::convert::truth)] subok: bool,
        #[pyo3(from_py_with = crate::convert::copy_arg)] copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let copy = copy == Some(true);
        // Without `subok` a subclass (`matrix`, `memmap`) comes back as an `Array`.
        let keep = subok || slf.is_exact_instance_of::<PyArray>();
        let ((to, sub), order) = (shaped_dtype(dtype, false)?, parse_order(Some(order))?);
        let same_value = casting == "same_value";
        let rule = Casting::parse(if same_value { "unsafe" } else { casting }).map_err(|_| {
            PyValueError::new_err(
                "casting must be one of 'no', 'equiv', 'safe', 'same_kind', or 'unsafe'",
            )
        })?;
        let a = slf.borrow().inner.clone();
        if let (DType::Opaque { .. }, DType::Str(0) | DType::Bytes(0)) = (a.dtype(), to) {
            return Err(PyTypeError::new_err(format!(
                "cannot cast dtype {} to <class 'numpy.dtypes.{}'>.",
                a.dtype(),
                if to == DType::Str(0) {
                    "StrDType"
                } else {
                    "BytesDType"
                }
            )));
        }
        // Only numbers have values to compare.
        let number = |d: DType| d.is_numeric() || d.native() == DType::F128;
        let numbers = number(a.dtype()) && number(to);
        if !numers::can_cast(a.dtype(), to, rule) || same_value && to != a.dtype() && !numbers {
            return Err(crate::error::cast_error(a.dtype(), to, casting));
        }
        if !sub.is_empty() {
            check_imaginary(py, a.dtype(), to)?;
            let out = guard_casts(py, "astype", a.len(), || {
                numers::structured::into_subarray(&a, to, &sub)?.try_copy_with(order)
            })?;
            return Ok(Py::new(py, PyArray::new(out))?.into_any());
        }
        let fits = match order {
            CopyOrder::C => a.is_c_contiguous(),
            CopyOrder::F => a.is_f_contiguous(),
            _ => true,
        };
        if !copy && keep && to == a.dtype() && fits {
            return Ok(slf.clone().into_any().unbind());
        }
        check_imaginary(py, a.dtype(), to)?;
        let convert = || {
            let c = if to == a.dtype() {
                a.clone()
            } else {
                // What does not fit is found below.
                match same_value {
                    true => numers::with_errstate(numers::ErrState::default(), || a.astype(to))?,
                    false => a.astype(to)?,
                }
            };
            if same_value {
                numers::check_same_value(&a, &c)?;
            }
            Ok(if to == a.dtype() || order != CopyOrder::K {
                c.try_copy_with(order)?
            } else {
                c
            })
        };
        // With `same_value` a value that does not fit is an error; otherwise a warning.
        let out = match same_value {
            true => guard(py, "astype", convert)?,
            false => guard_casts(py, "astype", a.len(), convert)?,
        };
        let out = Py::new(py, PyArray::new(out))?.into_any();
        if subok { kept(slf, out) } else { Ok(out) }
    }

    /// A copy of the array.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.copy.html
    #[pyo3(signature = (order="C"))]
    fn copy(slf: &Bound<'_, Self>, order: &str) -> PyResult<Py<PyAny>> {
        copied(slf, parse_order(Some(order))?)
    }

    fn __copy__(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        copied(slf, CopyOrder::K)
    }

    fn __deepcopy__(slf: &Bound<'_, Self>, _memo: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        copied(slf, CopyOrder::K)
    }

    /// The array with a new shape and the same data.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.reshape.html
    #[pyo3(signature = (*shape, order="C", copy=None))]
    fn reshape(
        slf: &Bound<'_, Self>,
        shape: &Bound<'_, PyTuple>,
        order: &str,
        copy: Option<bool>,
    ) -> PyResult<Py<PyArray>> {
        let py = slf.py();
        let dims = dims_of(shape)?;
        let a = slf.borrow().inner.clone();
        let order = memory_order(&a, parse_order(Some(order))?);
        let r = numers::shape::resolve_shape(&dims, a.len())
            .and_then(|s| numers::shape::reshape(&a, &s, order, copy));
        match r {
            Ok(r) => Self::wrap_view(slf, r),
            Err(numers::Error::LengthMismatch { .. }) => Err(PyValueError::new_err(format!(
                "cannot reshape array of size {} into shape {}",
                a.len(),
                crate::error::repr(&PyTuple::new(py, &dims)?.into_any()).replace(' ', "")
            ))),
            Err(e) => Err(crate::error::to_py(py, e, "reshape")),
        }
    }

    /// `a.view()`, `a.view(dtype)` or `a.view(type)`: the same memory, seen as `dtype`, as an
    /// array of `type` (`numers.recarray`).
    #[pyo3(signature = (dtype=None, r#type=None))]
    fn view(
        slf: &Bound<'_, Self>,
        dtype: Option<&Bound<'_, PyAny>>,
        r#type: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let is_type = |t: &Bound<'_, PyAny>| {
            t.cast::<pyo3::types::PyType>()
                .is_ok_and(|t| t.is_subclass_of::<PyArray>().unwrap_or(false))
        };
        // A class of NumPy's (NumPy's own code asks for one where it takes `slf` for an `ndarray`,
        // see `register_as_ndarray`) is NumPy's view of the same memory.
        let given: Vec<_> = [dtype, r#type].into_iter().flatten().collect();
        if let Some(numpy) = numpy_for(py, &given)? {
            let array = numpy.call_method1("asarray", (slf,))?;
            return Ok(array
                .call_method1("view", PyTuple::new(py, given)?)?
                .unbind());
        }
        let (dtype, kind) = match dtype {
            Some(d) if is_type(d) => (None, Some(d)),
            d => (d, r#type),
        };
        let view = Self::view_dtype(slf, dtype)?;
        let Some(kind) = kind.filter(|k| !k.is(slf.get_type())) else {
            return Ok(Self::wrap_view(slf, view)?.into_any());
        };
        let view = PyArray::derived(slf, view);
        if kind.is(py.get_type::<PyArray>()) {
            return Ok(Py::new(py, view)?.into_any());
        }
        if !is_type(kind) {
            return Err(PyTypeError::new_err("Cannot specify output type."));
        }
        Ok(Self::of_kind(slf, kind, &view)?.unbind())
    }

    /// Called on a new array of a subclass with the array it was made from; does nothing here.
    ///
    /// See https://numpy.org/doc/stable/user/basics.subclassing.html
    fn __array_finalize__(&self, _obj: Option<&Bound<'_, PyAny>>) {}

    /// The single elements of the records as a new last axis, a view; `None` where they cannot
    /// be one.
    fn _unstructured_view(slf: &Bound<'_, Self>) -> PyResult<Option<Py<PyArray>>> {
        let a = slf.borrow().inner.clone();
        match guard(slf.py(), "structured_to_unstructured", || {
            numers::structured::unstructured_view(&a)
        })? {
            Some(v) => Self::wrap_view(slf, v).map(Some),
            None => Ok(None),
        }
    }

    /// Makes this array, new and of a Python subclass (`numers.recarray`), a view of `other`.
    fn _view_of(slf: &Bound<'_, Self>, other: &Bound<'_, PyArray>) {
        let view = PyArray::derived(other, other.borrow().inner.clone());
        let mut me = slf.borrow_mut();
        me.inner = view.inner;
        me.base = view.base;
    }

    /// Sets every element to a scalar value.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.fill.html
    fn fill(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        crate::convert::set(py, &self.inner, &[IndexItem::Ellipsis], value)
    }

    /// The array as nested Python lists of Python scalars.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tolist.html
    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        tolist(py, &self.inner)
    }

    /// One element as a Python scalar.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.item.html
    #[pyo3(signature = (*args))]
    fn item<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let a = &self.inner;
        let e = match args.len() {
            0 if a.len() == 1 => self.first()?,
            0 => {
                return Err(PyValueError::new_err(
                    "can only convert an array of size 1 to a Python scalar",
                ));
            }
            1 if args.get_item(0)?.extract::<isize>().is_ok() => {
                let i: isize = args.get_item(0)?.extract()?;
                let n = a.len() as isize;
                let flat = if i < 0 { i + n } else { i };
                if !(0..n).contains(&flat) {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {i} is out of bounds for size {n}"
                    )));
                }
                self.flat_element(py, flat as usize)?
            }
            _ => {
                let key = match args.len() {
                    1 => sized::<Vec<isize>>(&args.get_item(0)?)?,
                    _ => args.extract::<Vec<isize>>()?,
                };
                let key: Vec<IndexItem> = key.into_iter().map(IndexItem::Int).collect();
                match guard_view(py, "item", || a.get(&key))? {
                    IndexOutput::Scalar(s) => Element::Scalar(s),
                    IndexOutput::Element(e) => guard_view(py, "item", || e.element(&[]))?,
                    IndexOutput::Array(_) => {
                        return Err(PyValueError::new_err(
                            "incorrect number of indices for array",
                        ));
                    }
                }
            }
        };
        scalar::element_builtin(py, e)
    }

    /// The raw bytes of the array's data.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tobytes.html
    #[pyo3(signature = (order="C"))]
    fn tobytes<'py>(&self, py: Python<'py>, order: &str) -> PyResult<Bound<'py, PyBytes>> {
        let order = memory_order(&self.inner, parse_order(Some(order))?);
        let in_order = match order {
            Order::C => self.inner.is_c_contiguous(),
            Order::F => self.inner.is_f_contiguous(),
        };
        // The bytes as they are, copied once; the elements of `StringDType` are no bytes.
        let c = match in_order && !self.inner.dtype().is_vstring() {
            true => self.inner.clone(),
            false => guard_sized(py, "tobytes", self.inner.len(), || {
                self.inner.try_copy(order)
            })?,
        };
        let n = c.nbytes();
        let bytes = guard_view(py, "tobytes", || {
            c.view_with_dtype(DType::U8, 0, &[n], &[1])
        })?;
        Ok(PyBytes::new(
            py,
            bytes.as_slice::<u8>().expect("contiguous bytes"),
        ))
    }

    /// Pickles as `numers._reconstruct(shape, typestr, bytes)`: no NumPy needed to unpickle.
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let rebuild = py.import("numers")?.getattr("_reconstruct")?;
        // As NumPy's, an array comes back in native byte order.
        let a = crate::convert::native(py, self.inner.clone())?;
        let dtype = a.dtype();
        if dtype.is_vstring() {
            let dtype = Bound::new(py, PyDType::from(dtype))?;
            let flat = guard(py, "pickle", || a.ravel(Order::C))?;
            let args = (self.shape(py)?, dtype, tolist(py, &flat)?);
            return Ok((rebuild, args.into_pyobject(py)?));
        }
        let dtype = match dtype.fields() {
            None => dtype.typestr().into_pyobject(py)?.into_any(),
            Some(_) => Bound::new(py, PyDType::from(dtype))?.into_any(),
        };
        // As NumPy, an array in Fortran order comes back in it.
        let order = match a.is_f_contiguous() && !a.is_c_contiguous() {
            true => "F",
            false => "C",
        };
        let data = PyArray::new(a).tobytes(py, order)?;
        let args = (self.shape(py)?, dtype, data, order);
        Ok((rebuild, args.into_pyobject(py)?))
    }

    /// Protocol 5 hands the memory itself to a pickler that asks for the buffers.
    fn __reduce_ex__<'py>(slf: &Bound<'py, Self>, protocol: i32) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let a = slf.borrow().inner.clone();
        let fortran = a.is_f_contiguous() && !a.is_c_contiguous();
        let plain = slf.is_exact_instance_of::<PyArray>()
            && a.dtype().is_native()
            && (a.dtype().is_numeric() && !a.dtype().holds_float128());
        if protocol < 5 || !plain || !(fortran || a.is_c_contiguous()) {
            return slf.call_method0("__reduce__");
        }
        let rebuild = py.import("numers")?.getattr("_reconstruct")?;
        let dtype = a.dtype().typestr().into_pyobject(py)?;
        let buffer = py
            .import("pickle")?
            .getattr("PickleBuffer")?
            .call1((slf,))?;
        let order = if fortran { "F" } else { "C" };
        let args = (slf.borrow().shape(py)?, dtype, buffer, order);
        Ok((rebuild, args).into_pyobject(py)?.into_any())
    }

    #[getter]
    fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let a = &self.inner;
        if a.dtype().is_vstring() {
            // NumPy asks `__array__`, which copies the strings.
            return Err(PyAttributeError::new_err(
                "the array interface cannot describe StringDType",
            ));
        }
        // Consumers turn the gaps of a `descr` into fields. Without this they ask `__array__`.
        let exact = a
            .dtype()
            .fields()
            .is_none_or(|l| l.pieces().is_some_and(|p| p.iter().all(Result::is_ok)));
        if a.dtype().holds_float128() {
            return Err(PyAttributeError::new_err(NO_NUMPY_FLOAT128));
        }
        if !exact {
            return Err(PyAttributeError::new_err(
                "the array interface cannot describe records with gaps",
            ));
        }
        // What another library writes into the copy of a field would be lost.
        let read_only = !a.is_writeable() || a.storage().is_linked();
        let d = PyDict::new(py);
        d.set_item("version", 3)?;
        d.set_item("shape", self.shape(py)?)?;
        d.set_item("typestr", a.dtype().typestr())?;
        d.set_item("descr", crate::dtype::descr(py, a.dtype())?)?;
        d.set_item("data", (a.as_ptr().expose_provenance(), read_only))?;
        d.set_item(
            "strides",
            if a.is_c_contiguous() {
                None
            } else {
                Some(self.strides(py)?)
            },
        )?;
        Ok(d)
    }

    /// NumPy's protocol, for `numpy.asarray(a)`: a NumPy array on the same memory.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        slf: &Bound<'py, Self>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let np = slf.py().import("numpy")?;
        let a = slf.borrow().inner.clone();
        if a.dtype().holds_float128() {
            return Err(PyTypeError::new_err(NO_NUMPY_FLOAT128));
        }
        let mut out = if a.dtype().is_vstring() {
            // NumPy has its own strings: a copy, always.
            if copy == Some(false) {
                return Err(PyValueError::new_err(crate::convert::NO_COPY));
            }
            let py = slf.py();
            let flat = guard(py, "__array__", || a.ravel(Order::C))?;
            let of = PyDict::new(py);
            of.set_item("dtype", crate::dtype::to_numpy(np.as_any(), a.dtype())?)?;
            np.call_method("array", (tolist(py, &flat)?,), Some(&of))?
                .call_method1("reshape", (PyTuple::new(py, a.shape())?,))?
        } else if a.dtype().is_numeric() {
            np.call_method1("asarray", (PyMemoryView::from(slf.as_any())?,))?
        } else {
            // As raw bytes: buffers have no formats for datetimes and for some records.
            let (size, shape, strides) = (a.itemsize(), a.shape(), a.strides());
            let raw = guard(slf.py(), "__array__", || {
                a.view_with_dtype(DType::opaque(size, 1)?, 0, shape, strides)
            })?;
            let raw = Bound::new(slf.py(), PyArray::derived(slf, raw))?;
            let raw = np.call_method1("asarray", (raw,))?; // through the array interface
            raw.call_method1("view", (crate::dtype::to_numpy(np.as_any(), a.dtype())?,))?
        };
        if let Some(d) = dtype.filter(|d| !d.is_none()) {
            let cast = out.call_method1("astype", (d,))?;
            if copy == Some(false)
                && !cast.is(&out)
                && !np
                    .call_method1("shares_memory", (&cast, &out))?
                    .is_truthy()?
            {
                return Err(PyValueError::new_err(crate::convert::NO_COPY));
            }
            out = cast;
        } else if copy == Some(true) {
            out = out.call_method0("copy")?;
        }
        Ok(out)
    }

    /// A NumPy array on the same memory (imports NumPy).
    fn to_numpy<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::__array__(slf, None, None)
    }

    // Worked examples: a reduction and a view, each forwarding to one core function.

    /// A view with the axes permuted.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.transpose.html
    #[pyo3(signature = (*axes))]
    fn transpose(slf: &Bound<'_, Self>, axes: &Bound<'_, PyTuple>) -> PyResult<Py<PyArray>> {
        let axes: Option<Vec<isize>> = match axes.len() {
            0 => None,
            1 if axes.get_item(0)?.is_none() => None,
            1 if axes.get_item(0)?.extract::<isize>().is_err() => {
                Some(whole_list(&axes.get_item(0)?)?)
            }
            _ => Some(whole_list(axes)?),
        };
        let a = slf.borrow().inner.clone();
        Self::wrap_view(
            slf,
            guard_view(slf.py(), "transpose", || a.transpose(axes.as_deref()))?,
        )
    }
}

impl PyArray {
    fn item0<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        scalar::element_builtin(py, self.flat_element(py, 0)?)
    }

    fn first(&self) -> PyResult<Element> {
        Python::attach(|py| self.flat_element(py, 0))
    }

    /// The element at a position in C order.
    fn flat_element(&self, py: Python<'_>, at: usize) -> PyResult<Element> {
        let a = &self.inner;
        guard_view(py, "item", || {
            let mut index = vec![0; a.ndim()];
            let mut rest = at;
            for (i, &n) in index.iter_mut().zip(a.shape()).rev() {
                (*i, rest) = (rest % n.max(1), rest / n.max(1));
            }
            if a.dtype().is_numeric() || a.dtype().is_time() {
                return a.get_scalar(&index).map(Element::Scalar);
            }
            a.element(&index)
        })
    }

    /// `int(a)`, `float(a)`, `complex(a)`: only for 0-d arrays, as in NumPy 2.5.
    fn convert<'py>(&self, py: Python<'py>, to: &str) -> PyResult<Bound<'py, PyAny>> {
        if self.inner.ndim() != 0 {
            return Err(PyTypeError::new_err(
                "only 0-dimensional arrays can be converted to Python scalars",
            ));
        }
        py.import("builtins")?
            .getattr(to)?
            .call1((self.item0(py)?,))
    }
}

/// `a.flags`: the memory layout and writeability of an array.
#[pyclass(name = "flagsobj", module = "numers")]
pub struct Flags(Py<PyArray>);

/// The name of a flag; as in NumPy it may be `bytes`.
fn flag_name(key: &Bound<'_, PyAny>) -> PyResult<String> {
    let bytes = key.extract::<Vec<u8>>().ok();
    let name = match (key.cast::<PyString>(), bytes) {
        (Ok(s), _) => s.to_str().ok().map(str::to_string),
        (_, Some(b)) => String::from_utf8(b).ok(),
        _ => None,
    };
    name.ok_or_else(|| PyKeyError::new_err("Unknown flag"))
}

#[pymethods]
impl Flags {
    /// Two sets of flags are equal if every flag is.
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Flags>()
            .is_ok_and(|o| o.borrow().num(py) == self.num(py))
    }

    #[getter]
    fn c_contiguous(&self, py: Python<'_>) -> bool {
        self.0.borrow(py).inner.is_c_contiguous()
    }

    #[getter]
    fn f_contiguous(&self, py: Python<'_>) -> bool {
        self.0.borrow(py).inner.is_f_contiguous()
    }

    #[getter]
    fn writeable(&self, py: Python<'_>) -> bool {
        self.0.borrow(py).inner.is_writeable()
    }

    #[setter]
    /// As in NumPy, the flag is set through `setflags`, which a subclass may override.
    fn set_writeable(&self, py: Python<'_>, on: bool) -> PyResult<()> {
        let a = self.0.bind(py);
        if a.is_exact_instance_of::<PyArray>() {
            return a.borrow_mut().set_writeable(py, on);
        }
        a.call_method1(pyo3::intern!(py, "setflags"), (on,))?;
        Ok(())
    }

    #[getter]
    fn aligned(&self, py: Python<'_>) -> bool {
        self.0.borrow(py).inner.is_aligned()
    }

    #[getter]
    fn owndata(&self, py: Python<'_>) -> bool {
        let a = self.0.borrow(py);
        a.base.is_none() && !a.inner.storage().is_mapped()
    }

    #[getter]
    fn writebackifcopy(&self) -> bool {
        false
    }

    #[getter]
    fn contiguous(&self, py: Python<'_>) -> bool {
        self.c_contiguous(py)
    }

    /// Fortran order and not C order.
    #[getter]
    fn fnc(&self, py: Python<'_>) -> bool {
        self.f_contiguous(py) && !self.c_contiguous(py)
    }

    #[getter]
    fn fortran(&self, py: Python<'_>) -> bool {
        self.f_contiguous(py)
    }

    /// Fortran order or C order.
    #[getter]
    fn forc(&self, py: Python<'_>) -> bool {
        self.f_contiguous(py) || self.c_contiguous(py)
    }

    /// Aligned and writeable.
    #[getter]
    fn behaved(&self, py: Python<'_>) -> bool {
        self.aligned(py) && self.writeable(py)
    }

    #[getter]
    fn carray(&self, py: Python<'_>) -> bool {
        self.behaved(py) && self.c_contiguous(py)
    }

    /// NumPy's test is of any of the three flags, not of all of them.
    #[getter]
    fn farray(&self, py: Python<'_>) -> bool {
        (self.aligned(py) || self.writeable(py) || self.f_contiguous(py)) && !self.c_contiguous(py)
    }

    /// The flags as the bits of NumPy's C API.
    #[getter]
    fn num(&self, py: Python<'_>) -> i32 {
        i32::from(self.c_contiguous(py))
            | i32::from(self.f_contiguous(py)) << 1
            | i32::from(self.owndata(py)) << 2
            | i32::from(self.aligned(py)) << 8
            | i32::from(self.writeable(py)) << 10
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(match &*flag_name(key)? {
            "C_CONTIGUOUS" | "C" | "CONTIGUOUS" => self.c_contiguous(py),
            "F_CONTIGUOUS" | "F" | "FORTRAN" => self.f_contiguous(py),
            "WRITEABLE" | "W" => self.writeable(py),
            "ALIGNED" | "A" => self.aligned(py),
            "OWNDATA" | "O" => self.owndata(py),
            "WRITEBACKIFCOPY" | "X" => false,
            "FNC" => self.fnc(py),
            "FORC" => self.forc(py),
            "BEHAVED" | "B" => self.behaved(py),
            "CARRAY" | "CA" => self.carray(py),
            "FARRAY" | "FA" => self.farray(py),
            _ => return Err(PyKeyError::new_err("Unknown flag")),
        })
    }

    fn __setitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>, on: bool) -> PyResult<()> {
        match &*flag_name(key)? {
            "WRITEABLE" | "W" => self.set_writeable(py, on),
            _ => Err(PyKeyError::new_err("Unknown flag")),
        }
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let t = |b: bool| if b { "True" } else { "False" };
        format!(
            "  C_CONTIGUOUS : {}\n  F_CONTIGUOUS : {}\n  OWNDATA : {}\n  WRITEABLE : {}\n  \
             ALIGNED : {}\n  WRITEBACKIFCOPY : False\n",
            t(self.c_contiguous(py)),
            t(self.f_contiguous(py)),
            t(self.owndata(py)),
            t(self.writeable(py)),
            t(self.aligned(py)),
        )
    }
}
