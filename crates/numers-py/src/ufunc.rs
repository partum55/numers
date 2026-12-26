//! `numers.add`, `numers.sin`, `numers.matmul`, ...: NumPy's ufunc objects on the core [`Ufunc`],
//! [`MixedUfunc`] and [`Gufunc`], with `out=`, `where=`, `casting=`, `dtype=` and the
//! `reduce`/`accumulate`/`reduceat`/`outer`/`at` methods.
#![forbid(unsafe_code)]

use pyo3::exceptions::{
    PyIndexError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyUserWarning, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyEllipsis, PyFloat, PyInt, PyString, PyTuple, PyType};

use numers::index::IndexItem;
use numers::reduce::ReduceOptions;
use numers::ufunc::{Arg, Gufunc, GufuncOptions, Input, MixedUfunc, Ufunc};
use numers::{Array, Casting, DType, Error, Scalar};

use crate::array::{_matmul, PyArray, casting_name, no_loop, result, ufunc_with, usual_call};
use crate::convert::{check_len, foreign, index_key, parse_order, sized, to_array};
use crate::dtype::{PyDType, to_dtype};
use crate::error::{check_imaginary, deprecated, guard, run, shape_text, to_py};
use crate::ffi::shared_mut;
use crate::scalar::Operand;

type Obj<'py> = Bound<'py, PyAny>;

#[derive(Clone, Copy)]
enum Kind {
    Plain(Ufunc),
    Mixed(MixedUfunc),
    Product(Gufunc),
}

/// The `__array_ufunc__` of the type of `o` that takes calls over (NEP 13): `None`, which refuses
/// them, or one written in Python that is not numers' own.
pub(crate) fn own_ufunc<'py>(o: &Obj<'py>) -> Option<Obj<'py>> {
    if o.is_exact_instance_of::<PyArray>()
        || o.is_none()
        || o.is_exact_instance_of::<PyFloat>()
        || o.is_exact_instance_of::<PyInt>()
    {
        return None;
    }
    let f = o
        .get_type()
        .getattr(pyo3::intern!(o.py(), "__array_ufunc__"))
        .ok()?;
    let takes = f.is_none()
        || f.is_instance_of::<pyo3::types::PyFunction>()
            && !f
                .getattr("__module__")
                .is_ok_and(|m| m.extract::<&str>().is_ok_and(|m| m == "numers._interop"));
    takes.then_some(f)
}

/// NEP 13 as NumPy does it: the `__array_ufunc__` of the operands, subclasses before their base
/// classes and else left to right, until one gives something else than `NotImplemented`. `None` if
/// no operand (`inputs`, `outs`, `where=`) has one.
fn dispatch<'py>(
    name: &str,
    py: Python<'py>,
    inputs: &[Obj<'py>],
    outs: &[Obj<'py>],
    kw: &Bound<'py, PyDict>,
) -> PyResult<Option<Py<PyAny>>> {
    let operands: Vec<Obj<'py>> = inputs
        .iter()
        .chain(outs)
        .cloned()
        .chain(kw.get_item("where")?)
        .collect();
    let mut hooks: Vec<(Obj<'py>, Obj<'py>)> = Vec::new();
    for o in &operands {
        let Some(f) = own_ufunc(o) else {
            continue;
        };
        if f.is_none() {
            return Err(PyTypeError::new_err(format!(
                "operand '{}' does not support ufuncs (__array_ufunc__=None)",
                o.get_type().name()?
            )));
        }
        let kind = o.get_type();
        if hooks.iter().any(|(_, seen)| seen.get_type().is(&kind)) {
            continue;
        }
        let at = hooks
            .iter()
            .position(|(_, seen)| kind.is_subclass(&seen.get_type()).unwrap_or(false))
            .unwrap_or(hooks.len());
        hooks.insert(at, (f, o.clone()));
    }
    if hooks.is_empty() {
        return Ok(None);
    }
    if !outs.is_empty() && !outs.iter().all(|o| o.is_none()) {
        kw.set_item("out", PyTuple::new(py, outs)?)?;
    }
    let ufunc = py.import("numers")?.getattr(name)?;
    for (f, o) in &hooks {
        let mut all = vec![
            o.clone(),
            ufunc.clone(),
            PyString::new(py, "__call__").into_any(),
        ];
        all.extend(inputs.iter().cloned());
        let r = f.call(PyTuple::new(py, all)?, Some(kw))?;
        if !r.is(py.NotImplemented()) {
            return Ok(Some(r.unbind()));
        }
    }
    let list = |v: &[Obj<'py>]| -> Vec<String> { v.iter().map(crate::error::repr).collect() };
    let mut called = list(inputs);
    if let Some(out) = kw.get_item("out")? {
        called.push(format!("out={}", crate::error::repr(&out)));
    }
    let kinds = operands
        .iter()
        .map(|o| Ok(format!("'{}'", o.get_type().name()?)))
        .collect::<PyResult<Vec<_>>>()?;
    Err(PyTypeError::new_err(format!(
        "operand type(s) all returned NotImplemented from __array_ufunc__({}, '__call__', {}): {}",
        crate::error::repr(&ufunc),
        called.join(", "),
        kinds.join(", ")
    )))
}

/// NEP 13 for `numers` ufuncs: the first operand or `out` whose type has
/// `__numers_ufunc__(name, args, kwargs)` (`numers.ma.MaskedArray`) takes the call; `None`
/// if there is none or it gives `NotImplemented`.
fn overridden<'py>(
    name: &str,
    py: Python<'py>,
    args: &[Obj<'py>],
    out: Option<&Obj<'py>>,
    kw: &Bound<'py, PyDict>,
) -> PyResult<Option<Py<PyAny>>> {
    let outs = outputs(out);
    let all_of = || args.iter().chain(&outs);
    // NEP 13: an object of another library, before the masked arrays it may be computed with.
    let others = || all_of().filter(|o| !o.is_instance_of::<PyArray>());
    if others().find_map(hook).is_none()
        && let Some(r) = dispatch(name, py, args, &outs, kw)?
    {
        return Ok(Some(r));
    }
    let Some(h) = others().find_map(hook).or_else(|| all_of().find_map(hook)) else {
        return Ok(None);
    };
    if let Some(o) = out {
        kw.set_item("out", o)?;
    }
    let r = h.call1((name, PyTuple::new(py, args)?, kw))?;
    Ok((!r.is(py.NotImplemented())).then(|| r.unbind()))
}

/// The objects of `out=`, one or a tuple of them; NumPy hands them to an override as a tuple.
fn outputs<'py>(out: Option<&Obj<'py>>) -> Vec<Obj<'py>> {
    match out {
        Some(o) => match o.cast::<PyTuple>() {
            Ok(t) => t.iter().collect(),
            Err(_) => vec![o.clone()],
        },
        None => Vec::new(),
    }
}

/// `a += b` where `b` overrides ufuncs (NEP 13): the ufunc with `out=a`, as NumPy calls it. `false`
/// if it does not, or has `__array_ufunc__ = None`, which in-place operators refuse. The result of
/// the call is dropped: `a` stays `a`.
pub fn overridden_inplace<'py>(name: &str, slf: &Obj<'py>, other: &Obj<'py>) -> PyResult<bool> {
    if hook(other).is_none() || other.getattr("__array_ufunc__").is_ok_and(|f| f.is_none()) {
        return Ok(false);
    }
    let py = slf.py();
    let args = [slf.clone(), other.clone()];
    Ok(overridden(name, py, &args, Some(slf), &PyDict::new(py))?.is_some())
}

/// The `__numers_ufunc__` of the type of `o`, for objects that are not plain arrays or numbers.
pub fn hook<'py>(o: &Obj<'py>) -> Option<Obj<'py>> {
    if o.is_exact_instance_of::<PyArray>()
        || o.is_none()
        || o.is_exact_instance_of::<PyFloat>()
        || o.is_exact_instance_of::<PyInt>()
    {
        return None;
    }
    o.get_type()
        .getattr(pyo3::intern!(o.py(), "__numers_ufunc__"))
        .ok()
}

/// The `__numers_wrap__` of the type of `o`, an array of a subclass that has one (`numers.matrix`),
/// which makes the results of a call with `o`, as NumPy's `__array_wrap__`.
fn wrapper<'py>(o: &Obj<'py>) -> Option<Obj<'py>> {
    if o.is_exact_instance_of::<PyArray>() || !o.is_instance_of::<PyArray>() {
        return None;
    }
    o.get_type()
        .getattr(pyo3::intern!(o.py(), "__numers_wrap__"))
        .ok()
}

fn wrapped(py: Python<'_>, wrap: Option<Obj<'_>>, r: Py<PyAny>) -> PyResult<Py<PyAny>> {
    match wrap {
        Some(w) => Ok(w.call1((r.bind(py),))?.unbind()),
        None => Ok(r),
    }
}

/// A function that works element by element on arrays, with broadcasting, like `numpy.ufunc`.
///
/// See https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html
#[pyclass(name = "ufunc", module = "numers", frozen, dict)]
pub struct PyUfunc(Kind);

/// Every ufunc by its NumPy name (`numers/__init__.py` puts them in the module).
#[pyfunction]
pub fn _ufuncs(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    let plain = Ufunc::ALL.iter().map(|&op| Kind::Plain(op));
    let mixed = MixedUfunc::ALL.map(Kind::Mixed);
    for kind in plain.chain(mixed).chain(Gufunc::ALL.map(Kind::Product)) {
        let name = PyUfunc(kind).__name__();
        let op = Bound::new(py, PyUfunc(kind))?;
        // In the instance's dict: a `__doc__` getter would hide the class's own.
        let doc = format!(
            "{}\n\nSee https://numpy.org/doc/stable/reference/generated/numpy.{name}.html",
            summary(name)
        );
        op.setattr("__doc__", doc)?;
        d.set_item(name, op)?;
    }
    Ok(d)
}

fn name(op: Ufunc) -> &'static str {
    op.name().to_str().expect("ufunc names are ASCII")
}

/// `out=`: an array or a 1-tuple of one.
pub fn out_of(out: Option<Obj<'_>>) -> PyResult<Option<Bound<'_, PyArray>>> {
    let Some(mut o) = out.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    if let Ok(t) = o.cast::<PyTuple>() {
        if t.len() != 1 {
            return Err(PyValueError::new_err(
                "The 'out' tuple must have exactly one entry",
            ));
        }
        o = t.get_item(0)?;
        if o.is_none() {
            return Ok(None);
        }
    }
    o.cast_into::<PyArray>()
        .map(Some)
        .map_err(|_| PyTypeError::new_err("return arrays must be of ArrayType"))
}

const PER_OPERAND: &str = "must use `...` as `out=...` and not per-operand/in a tuple";

/// `out=` as it was given: a missing one differs from `None`, which silences the warning about
/// `where` without `out`.
pub enum OutArg<'py> {
    Missing,
    Given(Obj<'py>),
}

impl<'py> OutArg<'py> {
    /// The `out` given, unless it is `None`.
    fn given(&self) -> Option<&Obj<'py>> {
        match self {
            OutArg::Given(o) if !o.is_none() => Some(o),
            _ => None,
        }
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for OutArg<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Ok(OutArg::Given(obj.to_owned()))
    }
}

/// The output arrays, and whether `out=...` asks for an array where a scalar would be returned.
type Outs<'py, const N: usize> = ([Option<Bound<'py, PyArray>>; N], bool);

impl<'py> OutArg<'py> {
    /// The array for a ufunc with one result.
    fn one(self) -> PyResult<Outs<'py, 1>> {
        let o = match self {
            OutArg::Missing => return Ok(([None], false)),
            OutArg::Given(o) if o.is_none() => return Ok(([None], false)),
            OutArg::Given(o) => o,
        };
        if o.is_instance_of::<PyEllipsis>() {
            return Ok(([None], true));
        }
        if let Ok(t) = o.cast::<PyTuple>()
            && t.iter().any(|x| x.is_instance_of::<PyEllipsis>())
        {
            return Err(PyTypeError::new_err(PER_OPERAND));
        }
        if o.cast::<PyTuple>().is_ok_and(|t| t.len() != 1) {
            return Err(wrong_count());
        }
        Ok(([out_of(Some(o))?], false))
    }

    /// The arrays for a ufunc with `n` results.
    fn many(self, n: usize) -> PyResult<(Vec<Option<Bound<'py, PyArray>>>, bool)> {
        if n == 1 {
            return self.one().map(|(o, keep)| (o.to_vec(), keep));
        }
        let o = match self {
            OutArg::Missing => return Ok((vec![None; n], false)),
            OutArg::Given(o) if o.is_none() => return Ok((vec![None; n], false)),
            OutArg::Given(o) if o.is_instance_of::<PyEllipsis>() => {
                return Ok((vec![None; n], true));
            }
            OutArg::Given(o) => o,
        };
        let t = o
            .cast_into::<PyTuple>()
            .map_err(|_| PyTypeError::new_err("'out' must be a tuple of arrays"))?;
        if t.len() != n {
            return Err(wrong_count());
        }
        let outs = t.iter().map(|x| {
            if x.is_instance_of::<PyEllipsis>() {
                return Err(PyTypeError::new_err(PER_OPERAND));
            }
            out_of(Some(x))
        });
        Ok((outs.collect::<PyResult<_>>()?, false))
    }
}

fn wrong_count() -> PyErr {
    PyValueError::new_err("The 'out' tuple must have exactly one entry per ufunc output")
}

/// `r` as an array even if it is a scalar (for `out=...`).
fn keep_array(py: Python<'_>, r: Py<PyAny>, keep: bool) -> PyResult<Py<PyAny>> {
    if !keep || r.bind(py).is_instance_of::<PyArray>() {
        return Ok(r);
    }
    let a = to_array(r.bind(py), None)?.0;
    Ok(Py::new(py, PyArray::new(a))?.into_any())
}

pub fn mask_of(w: Option<&Obj<'_>>) -> PyResult<Option<Array>> {
    match w {
        Some(w) if !w.is_none() && !w.is(&*pyo3::types::PyBool::new(w.py(), true)) => {
            Ok(Some(to_array(w, Some(DType::Bool))?.0))
        }
        _ => Ok(None),
    }
}

fn casting_of(s: &str) -> PyResult<Casting> {
    Casting::parse(s).map_err(|_| {
        PyValueError::new_err(format!(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe' (got '{s}')"
        ))
    })
}

fn dtype_of(d: Option<&Obj<'_>>) -> PyResult<Option<DType>> {
    d.filter(|d| !d.is_none()).map(to_dtype).transpose()
}

/// `where=` of a call: without `out` the other elements of the result have no meaning.
fn call_mask(w: Option<&Obj<'_>>, out: &OutArg<'_>) -> PyResult<Option<Array>> {
    let mask = mask_of(w)?;
    if let (Some(w), Some(_), OutArg::Missing) = (w, &mask, out) {
        let msg = c"'where' used without 'out', expect uninitialized memory in output. If this is \
                    intentional, use out=None.";
        PyErr::warn(w.py(), &w.py().get_type::<PyUserWarning>(), msg, 1)?;
    }
    Ok(mask)
}

/// A weak-or-strong operand, or the ufunc's `TypeError`.
fn operand(name: &str, obj: &Obj<'_>) -> PyResult<Operand> {
    Operand::of(obj)?.ok_or_else(|| no_types(name))
}

/// The `TypeError` of a ufunc that has no loop for its arguments.
fn no_types(name: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "ufunc '{name}' not supported for the input types, and the inputs could not be safely \
         coerced to any supported types according to the casting rule ''safe''"
    ))
}

/// The error of `a // b` in `divmod`: complex numbers have none.
pub fn no_divmod(py: Python<'_>, e: PyErr) -> PyErr {
    match e.value(py).to_string() == "invalid value" {
        true => no_types("divmod"),
        false => e,
    }
}

/// The `TypeError` for a `dtype=` or `signature=` that no loop has.
fn no_matching_loop(name: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "No loop matching the specified signature and casting was found for ufunc {name}"
    ))
}

pub fn cast_error(name: &str, operand: &str, from: DType, to: DType, casting: Casting) -> PyErr {
    PyTypeError::new_err(format!(
        "Cannot cast ufunc '{name}' {operand} from dtype({}) to dtype({}) with casting rule '{}'",
        from.repr_text(),
        to.repr_text(),
        casting_name(casting)
    ))
}

/// The error for operands (and outputs) whose shapes do not fit together.
fn shape_error(shapes: &[&[usize]]) -> PyErr {
    let shapes: String = shapes
        .iter()
        .map(|s| shape_text(s).replace(", ", ",") + " ")
        .collect();
    PyValueError::new_err(format!(
        "operands could not be broadcast together with shapes {shapes}"
    ))
}

fn unexpected(name: &str, keyword: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "{name}() got an unexpected keyword argument '{keyword}'"
    ))
}

#[derive(FromPyObject)]
pub enum AxisArg {
    One(isize),
    Many(#[pyo3(from_py_with = sized)] Vec<isize>),
}

/// `axis=` of a method that works along one axis only.
fn one_axis(axis: Option<AxisArg>, method: &str, ndim: usize) -> PyResult<isize> {
    match axis {
        None if ndim == 1 => Ok(0), // every axis of one is its only one
        Some(AxisArg::One(i)) => Ok(i),
        Some(AxisArg::Many(v)) if v.len() == 1 => Ok(v[0]),
        _ => Err(PyValueError::new_err(format!(
            "{method} does not allow multiple axes"
        ))),
    }
}

/// `initial=`: a missing one is the identity, `None` starts from the first element.
pub enum Initial {
    Missing,
    None,
    Value(Scalar),
    Quad(numers::f128),
}

impl<'a, 'py> FromPyObject<'a, 'py> for Initial {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if obj.is_none() {
            return Ok(Initial::None);
        }
        Ok(match crate::methods::initial_of(&obj)? {
            (Some(s), _) => Initial::Value(s),
            (None, Some(x)) => Initial::Quad(x),
            (None, None) => Initial::None,
        })
    }
}

/// The keywords of a ufunc call that few calls use.
#[derive(Default)]
struct Extra<'py> {
    order: Option<String>,
    signature: Option<Obj<'py>>,
    axes: Option<Obj<'py>>,
    axis: Option<isize>,
    keepdims: bool,
}

impl<'py> Extra<'py> {
    fn of(name: &str, product: bool, kwargs: Option<&Bound<'py, PyDict>>) -> PyResult<Self> {
        let mut x = Extra::default();
        for (k, v) in kwargs.into_iter().flatten() {
            match k.extract::<String>()?.as_str() {
                "subok" => drop(v.extract::<bool>()?),
                "order" => {
                    let order: Option<String> = v.extract()?;
                    parse_order(order.as_deref())?;
                    x.order = order;
                }
                "sig" | "signature" if x.signature.is_some() => {
                    return Err(PyTypeError::new_err(
                        "cannot specify both 'sig' and 'signature'",
                    ));
                }
                "sig" | "signature" => x.signature = Some(v).filter(|v| !v.is_none()),
                "axes" if product => x.axes = Some(v),
                "axis" if product => x.axis = Some(sized(&v)?),
                "keepdims" if product => x.keepdims = v.extract()?,
                k => return Err(unexpected(name, k)),
            }
        }
        Ok(x)
    }

    /// `r` in the memory order `order=`, if it is a new array.
    fn ordered(&self, py: Python<'_>, r: Py<PyAny>, is_out: bool) -> PyResult<Py<PyAny>> {
        let Some(order) = self.order.as_deref().filter(|_| !is_out) else {
            return Ok(r);
        };
        let Ok(a) = r.bind(py).cast::<PyArray>() else {
            return Ok(r);
        };
        let order = parse_order(Some(order))?;
        let inner = a.borrow().inner.clone();
        let a = guard(py, "copy", || inner.try_copy_with(order))?;
        Ok(Py::new(py, PyArray::new(a))?.into_any())
    }
}

impl PyUfunc {
    /// The dtypes of each loop: the operands, then the results.
    fn loops(&self) -> Vec<Vec<DType>> {
        match self.0 {
            Kind::Plain(op) => {
                let loops = op.loops().into_iter();
                loops
                    .map(|(run, res)| [vec![run; op.inputs()], vec![res]].concat())
                    .collect()
            }
            Kind::Mixed(op) => op.loops(),
            Kind::Product(op) => op.loops().into_iter().map(|d| vec![d; 3]).collect(),
        }
    }

    /// The `dtype=` that `signature=` stands for: `"dd->d"`, or a tuple of dtypes and `None`.
    fn signature_dtype(&self, sig: &Obj<'_>) -> PyResult<DType> {
        let (nin, nargs) = (self.nin(), self.nargs());
        let bad = || {
            PyValueError::new_err(format!(
                "a type-string for {}, requires {nin} typecode(s) before and {} after the -> sign",
                self.__name__(),
                self.nout()
            ))
        };
        let wanted: Vec<Option<DType>> = if let Ok(text) = sig.cast::<PyString>() {
            let text = text.to_string();
            let Some((i, o)) = text.split_once("->") else {
                return Err(match text.chars().count() {
                    1 => PyTypeError::new_err(
                        "Use `dtype` or  fill the tuple with more than one 'None'.",
                    ),
                    _ => bad(),
                });
            };
            if i.chars().count() != nin || o.chars().count() != self.nout() {
                return Err(bad());
            }
            i.chars()
                .chain(o.chars())
                .map(|c| to_dtype(PyString::new(sig.py(), &c.to_string()).as_any()).map(Some))
                .collect::<PyResult<_>>()?
        } else {
            let t = sig.cast::<PyTuple>().map_err(|_| {
                PyTypeError::new_err("the signature object to ufunc must be a string or a tuple.")
            })?;
            if t.len() != nargs {
                return Err(match t.len() {
                    1 => PyTypeError::new_err(
                        "Use `dtype` or  fill the tuple with more than one 'None'.",
                    ),
                    _ => PyValueError::new_err(format!(
                        "a type-tuple must be specified of length {nargs} for ufunc '{}'",
                        self.__name__()
                    )),
                });
            }
            t.iter()
                .map(|d| dtype_of(Some(&d)))
                .collect::<PyResult<_>>()?
        };
        // There is no list of time loops: the caller reads the unit of the one asked for.
        if let Some(&first) = wanted.iter().flatten().next()
            && (first.is_time() || first == DType::F128)
            && wanted.iter().flatten().all(|d| *d == first)
        {
            return Ok(first);
        }
        let fits = |l: &Vec<DType>| wanted.iter().zip(l).all(|(w, d)| w.is_none_or(|w| w == *d));
        let mut loops = self.loops().into_iter().filter(fits);
        // Loops with one dtype throughout are what `dtype=` can select.
        match (loops.next(), wanted.iter().flatten().next()) {
            (Some(l), Some(_)) if l.iter().all(|d| *d == l[0]) => Ok(l[0]),
            (Some(_), _) => Err(PyNotImplementedError::new_err(format!(
                "numers: {} takes no signature= with several dtypes",
                self.__name__()
            ))),
            (None, _) => Err(no_matching_loop(self.__name__())),
        }
    }

    /// `divmod`, `frexp`, `modf` and `ldexp`.
    fn call_mixed<'py>(
        py: Python<'py>,
        op: MixedUfunc,
        ops: &[Operand],
        (outs, keep): (Vec<Option<Bound<'py, PyArray>>>, bool),
        mask: Option<&Array>,
        casting: Casting,
        dtype: Option<DType>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let name = op.name();
        let held = ops
            .iter()
            .map(Operand::to_array)
            .collect::<PyResult<Vec<_>>>()?;
        // Python numbers are weak only next to an array or a numers scalar.
        let typed = ops
            .iter()
            .any(|o| matches!(o, Operand::Array(_) | Operand::Scalar(_)));
        let args: Vec<Arg<'_>> = ops
            .iter()
            .zip(&held)
            .map(|(o, a)| match *o {
                Operand::Int(v) if typed && i64::try_from(v).is_ok() => Arg::Int(v as i64),
                Operand::Float(v) if typed => Arg::Float(v),
                _ => Arg::Array(a),
            })
            .collect();
        let inner: Vec<Option<Array>> = outs
            .iter()
            .map(|o| o.as_ref().map(|o| o.borrow().inner.clone()))
            .collect();
        let refs: Vec<Option<&Array>> = inner.iter().map(Option::as_ref).collect();
        let what = match ops.iter().all(Operand::is_scalar) {
            true => format!("scalar {name}"),
            false => name.to_string(),
        };
        let r = run(py, &what, || {
            let into = refs.iter().map(|o| o.map(shared_mut)).collect();
            op.call(&args, dtype, into, mask, casting)
        })?;
        let r = r.map_err(|e| match e {
            Error::InvalidValue => no_types(name),
            Error::UnsupportedDType { .. } => no_matching_loop(name),
            Error::CastError { from, to } => {
                let out = refs
                    .iter()
                    .position(|o| o.is_some_and(|o| o.dtype().native() == to));
                let which = match out {
                    Some(i) if op.outputs() > 1 => format!("output {}", i + op.inputs()),
                    Some(_) => "output".to_string(),
                    None => {
                        let input = held.iter().position(|a| a.dtype() == from);
                        match op.inputs() {
                            1 => "input".to_string(),
                            _ => format!("input {}", input.unwrap_or(0)),
                        }
                    }
                };
                cast_error(name, &which, from, to, casting)
            }
            Error::ShapeMismatch => {
                let given = held.iter().chain(refs.iter().copied().flatten());
                let shapes: Vec<&[usize]> = given.map(Array::shape).collect();
                let Ok(all) = numers::layout::broadcast_many(&shapes) else {
                    return shape_error(&shapes);
                };
                let out = shapes[held.len()..].iter().find(|s| ***s != *all);
                let text = |s: &[usize]| shape_text(s).replace(", ", ",");
                PyValueError::new_err(format!(
                    "non-broadcastable output operand with shape {} doesn't match the broadcast \
                     shape {}",
                    text(out.unwrap_or(&shapes[0])),
                    text(&all)
                ))
            }
            e => to_py(py, e, name),
        })?;
        r.into_iter()
            .zip(outs)
            .map(|(r, o)| keep_array(py, result(py, r, o)?, keep))
            .collect()
    }

    fn call_product<'py>(
        py: Python<'py>,
        op: Gufunc,
        args: &[Obj<'py>],
        ([out], keep): Outs<'py, 1>,
        casting: Casting,
        dtype: Option<DType>,
        extra: &Extra<'py>,
    ) -> PyResult<Py<PyAny>> {
        let (name, signature) = (op.name(), op.signature());
        let (a, b) = (
            operand(name, &args[0])?.to_array()?,
            operand(name, &args[1])?.to_array()?,
        );
        if extra.keepdims && op != Gufunc::Vecdot {
            let [first, second, res] = op.core_dims(2, 2);
            let (what, core) = match second == first {
                true => ("output 0", res),
                false => ("input 1", second),
            };
            return Err(PyTypeError::new_err(format!(
                "{name} does not support keepdims: its signature {signature} requires {what} to \
                 have {core} core dimensions, but keepdims can only be used when all inputs have \
                 the same number of core dimensions and all outputs have no core dimensions."
            )));
        }
        if let Some(axes) = &extra.axes {
            if extra.axis.is_some() {
                return Err(PyTypeError::new_err(
                    "cannot specify both 'axis' and 'axes'",
                ));
            }
            if !axes.is_instance_of::<pyo3::types::PyList>() {
                return Err(PyTypeError::new_err("axes should be a list."));
            }
        }
        if extra.axis.is_some() && op != Gufunc::Vecdot {
            let cores = if op == Gufunc::Matmul { 3 } else { 2 };
            return Err(PyTypeError::new_err(format!(
                "{name}: axis can only be used with a single shared core dimension, not with the \
                 {cores} distinct ones implied by signature {signature}."
            )));
        }
        let cores = op.core_dims(a.ndim(), b.ndim());
        let axes = match (&extra.axes, extra.axis) {
            (Some(list), _) => Some({
                check_len(list)?;
                list.try_iter()?
                    .enumerate()
                    .map(|(i, item)| {
                        let item = item?;
                        if let Ok(ax) = item.extract::<isize>() {
                            let need = cores.get(i).copied().unwrap_or(1);
                            return match need {
                                0 | 1 => Ok(vec![ax]),
                                _ => Err(axis_error(
                                    py,
                                    format!(
                                        "{name}: operand {i} has {need} core dimensions, but the \
                                         axes item is a single integer."
                                    ),
                                )),
                            };
                        }
                        let t = item.cast_into::<PyTuple>().map_err(|_| {
                            PyTypeError::new_err(format!(
                                "axes item {i} should be a tuple, or a single integer."
                            ))
                        })?;
                        sized(t.as_any())
                    })
                    .collect::<PyResult<Vec<Vec<isize>>>>()?
            }),
            (None, Some(ax)) if extra.keepdims => Some(vec![vec![ax]; 3]),
            (None, Some(ax)) => Some(vec![vec![ax]; 2]),
            (None, None) => None,
        };
        let o = out.as_ref().map(|o| o.borrow().inner.clone());
        let opts = GufuncOptions {
            out: o.as_ref().map(shared_mut),
            dtype,
            casting,
            axes: axes.as_deref(),
            keepdims: extra.keepdims,
        };
        let r = run(py, name, || op.call(&a, &b, opts))?.map_err(|e| match e {
            Error::CastError { from, to } => {
                let which = match dtype {
                    Some(d) if d == to => format!("input {}", usize::from(a.dtype() != from)),
                    _ => "output".to_string(),
                };
                cast_error(name, &which, from, to, casting)
            }
            Error::ShapeMismatch => {
                let shapes = [Some(&a), Some(&b), o.as_ref()];
                shape_error(
                    &shapes
                        .into_iter()
                        .flatten()
                        .map(Array::shape)
                        .collect::<Vec<_>>(),
                )
            }
            e => to_py(py, e, name),
        })?;
        keep_array(py, result(py, r, out)?, keep)
    }

    #[allow(clippy::too_many_arguments)]
    fn call<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        out: OutArg<'py>,
        r#where: Option<Obj<'py>>,
        casting: &str,
        dtype: Option<Obj<'py>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let mut args: Vec<Obj<'py>> = args.iter().collect();
        // The usual call, with operands only.
        if let (Kind::Plain(op), OutArg::Missing, None, None, None) =
            (self.0, &out, &r#where, &dtype, kwargs)
            && args.len() == op.inputs()
            && !args.iter().any(|a| own_ufunc(a).is_some())
        {
            let refs: Vec<&Obj<'py>> = args.iter().collect();
            let done = ufunc_with(py, op, &refs, None, None, casting_of(casting)?, None)?;
            if let Some(r) = done {
                return Ok(r);
            }
            let kw = PyDict::new(py);
            return match overridden(self.__name__(), py, &args, None, &kw)? {
                Some(r) => Ok(r),
                None => Err(no_loop(op, &[])),
            };
        }
        let name = self.__name__();
        let (nin, nargs) = (self.nin(), self.nargs());
        let mut out = out;
        if args.len() < nin || args.len() > nargs {
            let were = if args.len() == 1 { "was" } else { "were" };
            return Err(PyTypeError::new_err(format!(
                "{name}() takes from {nin} to {nargs} positional arguments but {} {were} given",
                args.len()
            )));
        }
        if args.len() > nin {
            if let Kind::Plain(Ufunc::Maximum | Ufunc::Minimum) = self.0 {
                deprecated(
                    py,
                    "Passing more than 2 positional arguments to np.maximum and np.minimum is \
                     deprecated. If you meant to use the third argument as an output, use the \
                     `out` keyword argument instead. If you hoped to work with more than 2 inputs, \
                     combine them into a single array and get the extrema for the relevant axis.",
                )?;
            }
            if matches!(&out, OutArg::Given(o) if !o.is_none()) {
                return Err(PyTypeError::new_err(
                    "cannot specify 'out' as both a positional and keyword argument",
                ));
            }
            let mut given = args.split_off(nin);
            if given.iter().any(|o| o.is_instance_of::<PyEllipsis>()) {
                return Err(PyTypeError::new_err(
                    "out=... is only allowed as a keyword argument.",
                ));
            }
            out = OutArg::Given(if nargs - nin == 1 {
                given.remove(0)
            } else {
                given.resize(nargs - nin, py.None().into_bound(py));
                PyTuple::new(py, given)?.into_any()
            });
        }
        let takes = |a: &Obj<'py>| hook(a).is_some() || own_ufunc(a).is_some();
        if args
            .iter()
            .chain(&outputs(out.given()))
            .chain(&r#where)
            .any(takes)
        {
            // NumPy knows the names of the keywords before it hands them over.
            let product = matches!(self.0, Kind::Product(_));
            let mut signatures = 0;
            for (k, _) in kwargs.into_iter().flatten() {
                match k.extract::<String>()?.as_str() {
                    "subok" | "order" => {}
                    "sig" | "signature" => signatures += 1,
                    "axes" | "axis" | "keepdims" if product => {}
                    k => return Err(unexpected(name, k)),
                }
            }
            if signatures > 1 {
                return Err(PyTypeError::new_err(
                    "cannot specify both 'sig' and 'signature'",
                ));
            }
            if let OutArg::Given(o) = &out
                && !o.is_none()
                && !o.is_instance_of::<PyEllipsis>()
            {
                let (len, nout) = (outputs(Some(o)).len(), nargs - nin);
                if nout > 1 && !o.is_instance_of::<PyTuple>() {
                    return Err(PyTypeError::new_err("'out' must be a tuple of arrays"));
                }
                if len != nout {
                    return Err(PyValueError::new_err(
                        "The 'out' tuple must have exactly one entry per ufunc output",
                    ));
                }
            }
            let kw = match kwargs {
                Some(k) => k.copy()?,
                None => PyDict::new(py),
            };
            if let Some(w) = &r#where {
                kw.set_item("where", w)?;
            }
            if casting != "same_kind" {
                kw.set_item("casting", casting)?;
            }
            if let Some(d) = &dtype {
                kw.set_item("dtype", d)?;
            }
            if let Some(r) = overridden(self.__name__(), py, &args, out.given(), &kw)? {
                return Ok(r);
            }
            return Err(no_types(name));
        }
        if kwargs.is_none()
            && dtype.is_none()
            && r#where.is_none()
            && let (Kind::Product(Gufunc::Matmul), OutArg::Missing) = (self.0, &out)
        {
            let r = _matmul(&args[0], &args[1])?;
            return match r.is(py.NotImplemented()) {
                true => Err(no_types(name)),
                false => Ok(r),
            };
        }

        let casting = casting_of(casting)?;
        let mut dtype = dtype_of(dtype.as_ref())?;
        let extra = match kwargs {
            None => None,
            Some(_) => {
                let x = Extra::of(name, matches!(self.0, Kind::Product(_)), kwargs)?;
                if let Some(sig) = &x.signature {
                    if dtype.is_some() {
                        return Err(PyTypeError::new_err(
                            "cannot specify both 'signature' and 'dtype'",
                        ));
                    }
                    dtype = Some(self.signature_dtype(sig)?);
                }
                Some(x)
            }
        };
        let is_out =
            matches!(&out, OutArg::Given(o) if !o.is_none() && !o.is_instance_of::<PyEllipsis>());
        let r = match self.0 {
            Kind::Plain(op) => {
                let mask = call_mask(r#where.as_ref(), &out)?;
                let ([out], keep) = out.one()?;
                let dtype = match dtype {
                    None => None,
                    // A time dtype selects its class only, whatever the unit of the operands.
                    Some(DType::Datetime(u) | DType::Timedelta(u)) if u.is_generic() => None,
                    Some(d) if d.is_time() || !d.is_native() => {
                        return Err(PyTypeError::new_err(
                            "The `dtype` and `signature` arguments to ufuncs only select the \
                             general DType and not details such as the byte order or time unit.",
                        ));
                    }
                    Some(d) => op.loop_of_result(d).map_err(|_| no_matching_loop(name))?,
                };
                let refs: Vec<&Obj<'py>> = args.iter().collect();
                let done = ufunc_with(py, op, &refs, out, mask.as_ref(), casting, dtype)?;
                keep_array(py, done.ok_or_else(|| no_loop(op, &[]))?, keep)?
            }
            Kind::Mixed(op) => {
                let mask = call_mask(r#where.as_ref(), &out)?;
                let outs = out.many(op.outputs())?;
                let ops = args
                    .iter()
                    .map(|a| operand(name, a))
                    .collect::<PyResult<Vec<_>>>()?;
                let mut r = Self::call_mixed(py, op, &ops, outs, mask.as_ref(), casting, dtype)?;
                if let Some(x) = &extra {
                    r = r
                        .into_iter()
                        .map(|r| x.ordered(py, r, is_out))
                        .collect::<PyResult<_>>()?;
                }
                return match r.len() {
                    1 => Ok(r.remove(0)),
                    _ => Ok(PyTuple::new(py, r)?.into_any().unbind()),
                };
            }
            Kind::Product(op) => {
                if r#where.is_some() {
                    return Err(unexpected(name, "where"));
                }
                let x = extra.as_ref();
                let none = Extra::default();
                let x = x.unwrap_or(&none);
                Self::call_product(py, op, &args, out.one()?, casting, dtype, x)?
            }
        };
        match &extra {
            Some(x) => x.ordered(py, r, is_out),
            None => Ok(r),
        }
    }

    /// The core ufunc for a method that reduces or scans, or NumPy's error for the others.
    fn reducible(&self, method: &str) -> PyResult<Ufunc> {
        Err(match self.0 {
            Kind::Plain(op) if op.inputs() == 2 => return Ok(op),
            Kind::Mixed(MixedUfunc::Divmod) => PyValueError::new_err(format!(
                "{method} only supported for functions returning a single value"
            )),
            Kind::Mixed(MixedUfunc::Ldexp) => {
                PyNotImplementedError::new_err(format!("numers: ldexp.{method} is not implemented"))
            }
            Kind::Product(_) => {
                PyRuntimeError::new_err("Reduction not defined on ufunc with signature")
            }
            _ => PyValueError::new_err(format!("{method} only supported for binary functions")),
        })
    }
}

fn axis_error(py: Python<'_>, msg: String) -> PyErr {
    let class = py
        .import("numers.exceptions")
        .and_then(|m| m.getattr("AxisError"))
        .and_then(|c| Ok(c.cast_into::<PyType>()?));
    class.map_or_else(|e| e, |c| PyErr::from_type(c, msg))
}

/// Differences of datetimes are timedeltas, so `subtract` cannot go on from them.
fn subtractable(op: Ufunc, a: &Array, method: &str) -> PyResult<()> {
    if op == Ufunc::Subtract && matches!(a.dtype(), DType::Datetime(_)) {
        return Err(PyTypeError::new_err(format!(
            "the resolved dtypes are not compatible with subtract.{method}"
        )));
    }
    Ok(())
}

/// The error of `reduce`, `accumulate` and `reduceat`; `chosen`: the caller gave the dtype.
fn reduction_error(py: Python<'_>, op: Ufunc, e: Error, method: &str, chosen: bool) -> PyErr {
    match e {
        Error::UnsupportedDType { .. } if chosen || op.compares() => no_matching_loop(name(op)),
        Error::UnsupportedDType { .. } => no_loop(op, &[]),
        Error::IndexOutOfRange { index, len, .. } => PyIndexError::new_err(format!(
            "index {index} out-of-bounds in {}.{method} [0, {len})",
            name(op)
        )),
        Error::ShapeMismatch if method == "accumulate" => {
            PyValueError::new_err("provided out is the wrong size for the accumulation.")
        }
        Error::ShapeMismatch => PyValueError::new_err(format!(
            "output parameter for {}.{method} has the wrong shape",
            name(op)
        )),
        e => to_py(py, e, method),
    }
}

#[pymethods]
impl PyUfunc {
    #[getter]
    fn __name__(&self) -> &'static str {
        match self.0 {
            Kind::Plain(op) => name(op),
            Kind::Mixed(op) => op.name(),
            Kind::Product(op) => op.name(),
        }
    }

    #[getter]
    fn __qualname__(&self) -> &'static str {
        self.__name__()
    }

    #[getter]
    fn nin(&self) -> usize {
        match self.0 {
            Kind::Plain(op) => op.inputs(),
            Kind::Mixed(op) => op.inputs(),
            Kind::Product(_) => 2,
        }
    }

    #[getter]
    fn nout(&self) -> usize {
        match self.0 {
            Kind::Mixed(op) => op.outputs(),
            _ => 1,
        }
    }

    #[getter]
    fn nargs(&self) -> usize {
        self.nin() + self.nout()
    }

    /// The loops as NumPy writes them, `"dd->d"`.
    #[getter]
    fn types(&self) -> Vec<String> {
        let text = |l: Vec<DType>| {
            let codes: Vec<char> = l.into_iter().map(DType::char_code).collect();
            let (i, o) = codes.split_at(self.nin());
            let (i, o): (String, String) = (i.iter().collect(), o.iter().collect());
            format!("{i}->{o}")
        };
        let mut all: Vec<String> = self.loops().into_iter().map(text).collect();
        // NumPy lists `long long` loops (`q`) after those of `long`, which numers has once.
        let long_long: Vec<String> = all
            .iter()
            .filter(|t| t.starts_with(['l', 'L']))
            .map(|t| t.replace('l', "q").replace('L', "Q"))
            .collect();
        if let Some(at) = all.iter().rposition(|t| t.starts_with('L')) {
            all.splice(at + 1..at + 1, long_long);
        }
        all
    }

    #[getter]
    fn ntypes(&self) -> usize {
        self.types().len()
    }

    #[getter]
    fn identity<'py>(&self, py: Python<'py>) -> PyResult<Option<Obj<'py>>> {
        let Kind::Plain(op) = self.0 else {
            return Ok(None);
        };
        op.identity()
            .map(|s| crate::scalar::builtin(py, s))
            .transpose()
    }

    #[getter]
    fn signature(&self) -> Option<&'static str> {
        match self.0 {
            Kind::Product(op) => Some(op.signature()),
            _ => None,
        }
    }

    #[getter]
    fn __signature__<'py>(&self, py: Python<'py>) -> PyResult<Obj<'py>> {
        let x = if self.nin() == 1 { "x" } else { "x1, x2" };
        let out = if self.nout() == 1 {
            "None"
        } else {
            "(None, None)"
        };
        let extra = match self.0 {
            Kind::Product(_) => "axes=None, axis=None, keepdims=False",
            _ => "where=True",
        };
        let code = format!(
            "__import__('inspect').signature(lambda {x}, /, out={out}, *, {extra}, \
             casting='same_kind', order='K', dtype=None, subok=True, signature=None: None)"
        );
        py.eval(&std::ffi::CString::new(code)?, None, None)
    }

    fn __repr__(&self) -> String {
        format!("<ufunc '{}'>", self.__name__())
    }

    /// Pickled by name, as NumPy's ufuncs.
    fn __reduce__(&self) -> &'static str {
        self.__name__()
    }

    #[pyo3(signature = (*args, out=OutArg::Missing, r#where=None, casting="same_kind", dtype=None, **kwargs))]
    #[allow(clippy::too_many_arguments)]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        out: OutArg<'py>,
        r#where: Option<Obj<'py>>,
        casting: &str,
        dtype: Option<Obj<'py>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        if let (Kind::Plain(op), OutArg::Missing, None, None, None) =
            (self.0, &out, &r#where, &dtype, kwargs)
            && args.len() == op.inputs()
            && casting == "same_kind"
        {
            let operands = [args.get_item(0)?, args.get_item(args.len() - 1)?];
            let refs = [&operands[0], &operands[1]];
            if let Some(r) = usual_call(py, op, &refs[..args.len()], Casting::SameKind)? {
                return Ok(r);
            }
        }
        // An `out` given by the caller is returned as it is.
        let given = args.len() > self.nin() || out.given().is_some_and(|o| !o.is_none());
        let wrap = args.iter().find_map(|a| wrapper(&a)).filter(|_| !given);
        let r = self.call(py, args, out, r#where, casting, dtype, kwargs)?;
        wrapped(py, wrap, r)
    }

    /// The ufunc applied along `axis` from the first element to the last.
    #[pyo3(signature = (array, /, axis=Some(AxisArg::One(0)), dtype=None, out=OutArg::Missing, keepdims=false, initial=Initial::Missing, r#where=None))]
    #[allow(clippy::too_many_arguments)]
    fn reduce<'py>(
        &self,
        py: Python<'py>,
        array: &Obj<'py>,
        axis: Option<AxisArg>,
        dtype: Option<Obj<'py>>,
        out: OutArg<'py>,
        keepdims: bool,
        initial: Initial,
        r#where: Option<Obj<'py>>,
    ) -> PyResult<Py<PyAny>> {
        let op = self.reducible("reduce")?;
        let a = to_array(array, None)?.0;
        let axes = match axis {
            Some(AxisArg::Many(v)) if a.ndim() == 0 && !v.is_empty() => {
                numers::resolve_axis(v[0], 0).map_err(|e| to_py(py, e, "reduce"))?;
                Some(v)
            }
            Some(AxisArg::One(i)) => Some(vec![i]),
            Some(AxisArg::Many(v)) => Some(v),
            None => None,
        };
        subtractable(op, &a, "reduce")?;
        let dtype = dtype_of(dtype.as_ref())?;
        let ([out], keep) = out.one()?;
        let wrap = wrapper(array).filter(|_| out.is_none());
        let mask = mask_of(r#where.as_ref())?;
        if matches!(initial, Initial::None) && (mask.is_some() || a.is_empty()) {
            return Err(PyValueError::new_err(match mask {
                Some(_) => format!(
                    "reduction operation '{}' does not have an identity, so to use a where mask \
                     one has to specify 'initial'",
                    name(op)
                ),
                None => format!(
                    "zero-size array to reduction operation {} which has no identity",
                    name(op)
                ),
            }));
        }
        let o = out.as_ref().map(|o| o.borrow().inner.clone());
        let quad = match initial {
            Initial::Quad(x) => Some(x),
            _ => None,
        };
        let opts = ReduceOptions {
            keepdims,
            dtype,
            out: o.as_ref().map(shared_mut),
            initial: match initial {
                Initial::Value(s) => Some(s),
                _ => None,
            },
            where_: mask.as_ref(),
            ..Default::default()
        };
        if let Some(d) = dtype {
            check_imaginary(py, a.dtype(), d)?;
        }
        let r = run(py, "reduce", || {
            numers::reporting_casts("reduce", || match quad {
                Some(x) => op.reduce_from(&a, axes.as_deref(), opts, x),
                None => op.reduce(&a, axes.as_deref(), opts),
            })
        })?
        .map_err(|e| reduction_error(py, op, e, "reduce", dtype.is_some()))?;
        wrapped(py, wrap, keep_array(py, result(py, r, out)?, keep)?)
    }

    /// Every partial result of `reduce`.
    #[pyo3(signature = (array, /, axis=Some(AxisArg::One(0)), dtype=None, out=OutArg::Missing))]
    fn accumulate<'py>(
        &self,
        py: Python<'py>,
        array: &Obj<'py>,
        axis: Option<AxisArg>,
        dtype: Option<Obj<'py>>,
        out: OutArg<'py>,
    ) -> PyResult<Py<PyAny>> {
        let op = self.reducible("accumulate")?;
        let a = to_array(array, None)?.0;
        if a.ndim() == 0 {
            return Err(PyTypeError::new_err("cannot accumulate on a scalar"));
        }
        let axis = one_axis(axis, "accumulate", a.ndim())?;
        subtractable(op, &a, "accumulate")?;
        let dtype = dtype_of(dtype.as_ref())?;
        let ([out], _) = out.one()?;
        let wrap = wrapper(array).filter(|_| out.is_none());
        let o = out.as_ref().map(|o| o.borrow().inner.clone());
        if let Some(d) = dtype {
            check_imaginary(py, a.dtype(), d)?;
        }
        let r = run(py, "accumulate", || {
            numers::reporting_casts("accumulate", || {
                op.accumulate(&a, axis, dtype, o.as_ref().map(shared_mut))
            })
        })?
        .map_err(|e| reduction_error(py, op, e, "accumulate", dtype.is_some()))?;
        wrapped(py, wrap, result(py, r, out)?)
    }

    /// Reductions over the slices that `indices` start.
    #[pyo3(signature = (array, /, indices, axis=Some(AxisArg::One(0)), dtype=None, out=OutArg::Missing))]
    fn reduceat<'py>(
        &self,
        py: Python<'py>,
        array: &Obj<'py>,
        indices: &Obj<'py>,
        axis: Option<AxisArg>,
        dtype: Option<Obj<'py>>,
        out: OutArg<'py>,
    ) -> PyResult<Py<PyAny>> {
        let op = self.reducible("reduceat")?;
        let (a, at) = (to_array(array, None)?.0, to_array(indices, None)?.0);
        if a.ndim() == 0 {
            return Err(PyTypeError::new_err("cannot reduceat on a scalar"));
        }
        let axis = one_axis(axis, "reduceat", a.ndim())?;
        subtractable(op, &a, "reduceat")?;
        let dtype = dtype_of(dtype.as_ref())?;
        let ([out], _) = out.one()?;
        let wrap = wrapper(array).filter(|_| out.is_none());
        let o = out.as_ref().map(|o| o.borrow().inner.clone());
        if let Some(d) = dtype {
            check_imaginary(py, a.dtype(), d)?;
        }
        let r = run(py, "reduceat", || {
            numers::reporting_casts("reduceat", || {
                op.reduceat(&a, &at, axis, dtype, o.as_ref().map(shared_mut))
            })
        })?
        .map_err(|e| reduction_error(py, op, e, "reduceat", dtype.is_some()))?;
        wrapped(py, wrap, result(py, r, out)?)
    }

    /// The ufunc for every pair of an element of `a` and one of `b`.
    #[pyo3(signature = (*args, out=OutArg::Missing, **kwargs))]
    fn outer<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        out: OutArg<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let this = slf.get();
        if matches!(this.0, Kind::Product(_)) {
            return Err(PyTypeError::new_err(
                "method outer is not allowed in ufunc with non-trivial signature",
            ));
        }
        if this.nin() != 2 {
            return Err(PyValueError::new_err(
                "outer product only supported for binary functions",
            ));
        }
        if args.len() != 2 {
            return Err(PyTypeError::new_err("exactly two arguments expected"));
        }
        // Arrays with their own ufuncs, masked ones, keep their masks through the call below.
        if args.iter().any(|a| hook(&a).is_some()) {
            let asanyarray = py.import("numers")?.getattr("asanyarray")?;
            let a = asanyarray.call1((args.get_item(0)?,))?;
            let b = asanyarray.call1((args.get_item(1)?,))?;
            let mut shape: Vec<usize> = a.getattr("shape")?.extract()?;
            let ndim: usize = b.getattr("ndim")?.extract()?;
            shape.resize(shape.len() + ndim, 1);
            let a = a.call_method1("reshape", (PyTuple::new(py, shape)?,))?;
            let kwargs = match kwargs {
                Some(k) => k.copy()?,
                None => PyDict::new(py),
            };
            if let OutArg::Given(o) = out {
                kwargs.set_item("out", o)?;
            }
            return Ok(slf.call((a, b), Some(&kwargs))?.unbind());
        }
        let name = this.__name__();
        let (x, y) = (
            operand(name, &args.get_item(0)?)?,
            operand(name, &args.get_item(1)?)?,
        );
        if let (Kind::Plain(op), None) = (this.0, kwargs) {
            let ([out], keep) = out.one()?;
            let o = out.as_ref().map(|o| o.borrow().inner.clone());
            let r = run(py, name, || {
                op.outer_inputs(x.input(None), y.input(None), o.as_ref().map(shared_mut))
            })?
            .map_err(|e| match e {
                Error::InvalidValue => no_loop(op, &[x, y]),
                e => to_py(py, e, name),
            })?;
            return keep_array(py, result(py, r, out)?, keep);
        }
        // The call broadcasts `a` with as many new axes as `b` has against `b`.
        let (a, b) = (x.to_array()?, y.to_array()?);
        let mut shape = a.shape().to_vec();
        let mut strides = a.strides().to_vec();
        shape.resize(a.ndim() + b.ndim(), 1);
        strides.resize(a.ndim() + b.ndim(), 0);
        let a = guard(py, name, || a.view(0, &shape, &strides))?;
        let kwargs = match kwargs {
            Some(k) => k.copy()?,
            None => PyDict::new(py),
        };
        if let OutArg::Given(o) = out {
            kwargs.set_item("out", o)?;
        }
        let pair = (PyArray::new(a), PyArray::new(b));
        Ok(slf.call(pair, Some(&kwargs))?.unbind())
    }

    /// `a[indices] = ufunc(a[indices], b)` in place, once for every time an element is selected.
    #[pyo3(signature = (a, indices, b=None, /))]
    fn at<'py>(
        &self,
        py: Python<'py>,
        a: &Obj<'py>,
        indices: &Obj<'py>,
        b: Option<Obj<'py>>,
    ) -> PyResult<()> {
        let op = match self.0 {
            Kind::Plain(op) => op,
            Kind::Product(op) => {
                let (name, signature) = (op.name(), op.signature());
                return Err(PyTypeError::new_err(format!(
                    "{name}.at does not support ufunc with non-trivial signature: {name} has \
                     signature {signature}."
                )));
            }
            Kind::Mixed(MixedUfunc::Ldexp) => {
                return Err(PyNotImplementedError::new_err(
                    "numers: ldexp.at is not implemented",
                ));
            }
            Kind::Mixed(_) => {
                return Err(PyValueError::new_err(
                    "Only single output ufuncs supported at this time",
                ));
            }
        };
        // Writable memory of another library (a NumPy array, a `memoryview`) is changed in place.
        let target = match a.cast::<PyArray>() {
            Ok(a) => a.borrow().inner.clone(),
            Err(_) => {
                foreign(a)?.ok_or_else(|| PyTypeError::new_err("first operand must be array"))?
            }
        };
        let key: Vec<IndexItem> = index_key(indices)?;
        let b = b
            .filter(|b| !b.is_none())
            .map(|b| operand(name(op), &b))
            .transpose()?;
        run(py, name(op), || {
            op.at_index(shared_mut(&target), &key, b.as_ref().map(|b| b.input(None)))
        })?
        .map_err(|e| match e {
            Error::UnsupportedDType { .. } => no_loop(op, &[]),
            e => to_py(py, e, name(op)),
        })
    }

    /// The dtypes that a call with operands (and outputs) of `dtypes` uses; `int`, `float` and
    /// `complex` stand for Python numbers, `None` for an output that is not given.
    #[pyo3(signature = (dtypes, *, signature=None, casting=None, reduction=false))]
    fn resolve_dtypes<'py>(
        &self,
        py: Python<'py>,
        dtypes: &Bound<'py, PyTuple>,
        signature: Option<Obj<'py>>,
        casting: Option<&str>,
        reduction: bool,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let name = self.__name__();
        let Kind::Plain(op) = self.0 else {
            return Err(PyNotImplementedError::new_err(format!(
                "numers: {name}.resolve_dtypes is not implemented"
            )));
        };
        let nin = op.inputs();
        if dtypes.len() != nin + 1 {
            return Err(PyTypeError::new_err(
                "resolve_dtypes: The dtypes must be a tuple of `ufunc.nargs` length.",
            ));
        }
        let casting = casting_of(casting.unwrap_or("same_kind"))?;
        // No ufunc has a loop for a subarray.
        if dtypes
            .iter()
            .any(|d| d.cast::<PyDType>().is_ok_and(|d| d.get().is_subarray()))
        {
            return Err(no_types(name));
        }
        // Strings compare as they are.
        if op.compares() && !reduction && signature.is_none() {
            let (a, b) = (
                dtype_of(Some(&dtypes.get_item(0)?))?,
                dtype_of(Some(&dtypes.get_item(1)?))?,
            );
            if let (Some(a), Some(b)) = (a, b)
                && a.is_text()
                && a.kind_char() == b.kind_char()
            {
                let found = [a, b, DType::Bool].map(|d| Bound::new(py, PyDType::from(d)));
                return PyTuple::new(py, found.into_iter().collect::<PyResult<Vec<_>>>()?);
            }
        }
        let chosen = signature
            .filter(|s| !s.is_none())
            .map(|s| self.signature_dtype(&s))
            .transpose()?;
        let typed = |d: Option<DType>| {
            d.ok_or_else(|| {
                PyTypeError::new_err(
                    "All input dtypes must be provided (except the first one in reductions)",
                )
            })
        };
        let found = if reduction {
            if nin != 2 {
                return Err(PyValueError::new_err(
                    "ufunc is not configured for reduction or has not 2 inputs and 1 output.",
                ));
            }
            let a = typed(dtype_of(Some(&dtypes.get_item(1)?))?)?;
            let out = dtype_of(Some(&dtypes.get_item(0)?))?;
            let d = op
                .reduction_dtype(a, chosen, out)
                .map_err(|e| reduction_error(py, op, e, "reduce", chosen.is_some()))?;
            [d; 3].to_vec()
        } else {
            let mut inputs = Vec::with_capacity(nin);
            for d in dtypes.iter().take(nin) {
                inputs.push(if d.is(py.get_type::<PyInt>()) {
                    Input::Int(0)
                } else if d.is(py.get_type::<PyFloat>()) {
                    Input::Float(0.0)
                } else if d.is(py.get_type::<PyComplex>()) {
                    Input::Complex(Default::default())
                } else {
                    let d = typed(dtype_of(Some(&d))?)?;
                    Input::Scalar(guard(py, name, || Scalar::zero(d))?)
                });
            }
            let (mut run, mut res) = op.types_inputs(&inputs).ok_or_else(|| no_loop(op, &[]))?;
            if let Some(d) = chosen {
                (run, res) = (d, d);
            }
            for (i, x) in inputs.iter().enumerate() {
                if let Input::Scalar(s) = x
                    && !numers::can_cast(s.dtype(), run, casting)
                {
                    return Err(cast_error(
                        name,
                        &format!("input {i}"),
                        s.dtype(),
                        run,
                        casting,
                    ));
                }
            }
            if let Some(o) = dtype_of(Some(&dtypes.get_item(nin)?))?
                && !numers::can_cast(res, o, casting)
            {
                return Err(cast_error(name, "output", res, o, casting));
            }
            [vec![run; nin], vec![res]].concat()
        };
        let found = found.into_iter().map(|d| Bound::new(py, PyDType::from(d)));
        PyTuple::new(py, found.collect::<PyResult<Vec<_>>>()?)
    }
}

/// What each ufunc computes, in one sentence (its `__doc__`).
fn summary(name: &str) -> &'static str {
    match name {
        "absolute" => "The absolute value, element-wise.",
        "add" => "The sum of the inputs, element-wise.",
        "arccos" => "The inverse cosine, element-wise.",
        "arccosh" => "The inverse hyperbolic cosine, element-wise.",
        "arcsin" => "The inverse sine, element-wise.",
        "arcsinh" => "The inverse hyperbolic sine, element-wise.",
        "arctan" => "The inverse tangent, element-wise.",
        "arctan2" => "The angle of the point (x2, x1), in the right quadrant, element-wise.",
        "arctanh" => "The inverse hyperbolic tangent, element-wise.",
        "bitwise_and" => "The bit-wise AND of the inputs, element-wise.",
        "bitwise_count" => "The number of 1-bits in the absolute value, element-wise.",
        "bitwise_or" => "The bit-wise OR of the inputs, element-wise.",
        "bitwise_xor" => "The bit-wise XOR of the inputs, element-wise.",
        "cbrt" => "The cube root, element-wise.",
        "ceil" => "The smallest integer not below the input, element-wise.",
        "conjugate" => "The complex conjugate, element-wise.",
        "copysign" => "x1 with the sign of x2, element-wise.",
        "cos" => "The cosine, element-wise.",
        "cosh" => "The hyperbolic cosine, element-wise.",
        "deg2rad" | "radians" => "Degrees converted to radians, element-wise.",
        "degrees" | "rad2deg" => "Radians converted to degrees, element-wise.",
        "divide" => "The true quotient of the inputs, element-wise.",
        "divmod" => "The floor quotient and the remainder at once, element-wise.",
        "equal" => "x1 == x2, element-wise.",
        "exp" => "The exponential, element-wise.",
        "exp2" => "2 to the power of the input, element-wise.",
        "expm1" => "exp(x) - 1, accurate for small x, element-wise.",
        "fabs" => "The absolute value of real input, element-wise.",
        "float_power" => "x1 to the power x2 in at least float64, element-wise.",
        "floor" => "The largest integer not above the input, element-wise.",
        "floor_divide" => "The quotient rounded down, Python's //, element-wise.",
        "fmax" => "The larger input, ignoring NaNs, element-wise.",
        "fmin" => "The smaller input, ignoring NaNs, element-wise.",
        "fmod" => {
            "The remainder of division with the sign of the dividend (C's fmod), element-wise."
        }
        "frexp" => "The mantissa and the power-of-two exponent, element-wise.",
        "gcd" => "The greatest common divisor of |x1| and |x2|, element-wise.",
        "greater" => "x1 > x2, element-wise.",
        "greater_equal" => "x1 >= x2, element-wise.",
        "heaviside" => "The Heaviside step function, with x2 at zero, element-wise.",
        "hypot" => "The hypotenuse of a right triangle with legs x1 and x2, element-wise.",
        "invert" => "The bit-wise NOT, element-wise.",
        "isfinite" => "Whether the input is neither infinite nor NaN, element-wise.",
        "isinf" => "Whether the input is positive or negative infinity, element-wise.",
        "isnan" => "Whether the input is NaN, element-wise.",
        "isnat" => "Whether the input is NaT (not a time), element-wise.",
        "lcm" => "The lowest common multiple of |x1| and |x2|, element-wise.",
        "ldexp" => "x1 * 2**x2, element-wise.",
        "left_shift" => "The bits of x1 shifted left by x2, element-wise.",
        "less" => "x1 < x2, element-wise.",
        "less_equal" => "x1 <= x2, element-wise.",
        "log" => "The natural logarithm, element-wise.",
        "log10" => "The base-10 logarithm, element-wise.",
        "log1p" => "log(1 + x), accurate for small x, element-wise.",
        "log2" => "The base-2 logarithm, element-wise.",
        "logaddexp" => "log(exp(x1) + exp(x2)), without overflow, element-wise.",
        "logaddexp2" => "log2(2**x1 + 2**x2), without overflow, element-wise.",
        "logical_and" => "x1 AND x2 as truth values, element-wise.",
        "logical_not" => "NOT x as a truth value, element-wise.",
        "logical_or" => "x1 OR x2 as truth values, element-wise.",
        "logical_xor" => "x1 XOR x2 as truth values, element-wise.",
        "matmul" => "The matrix product of two arrays.",
        "matvec" => "The matrix-vector product of two arrays.",
        "maximum" => "The larger input, propagating NaNs, element-wise.",
        "minimum" => "The smaller input, propagating NaNs, element-wise.",
        "modf" => "The fractional and the integral parts, element-wise.",
        "multiply" => "The product of the inputs, element-wise.",
        "negative" => "The negation, element-wise.",
        "nextafter" => "The next floating-point value after x1 towards x2, element-wise.",
        "not_equal" => "x1 != x2, element-wise.",
        "positive" => "The input itself (unary +), element-wise.",
        "power" => "x1 to the power x2, element-wise.",
        "reciprocal" => "1 / x, element-wise.",
        "remainder" => {
            "The remainder of division with the sign of the divisor (Python's %), element-wise."
        }
        "right_shift" => "The bits of x1 shifted right by x2, element-wise.",
        "rint" => "The nearest integer, ties to even, element-wise.",
        "sign" => "-1, 0 or 1 by the sign of the input, element-wise.",
        "signbit" => "Whether the sign bit is set, element-wise.",
        "sin" => "The sine, element-wise.",
        "sinh" => "The hyperbolic sine, element-wise.",
        "spacing" => "The distance to the nearest adjacent float, element-wise.",
        "sqrt" => "The non-negative square root, element-wise.",
        "square" => "The square, element-wise.",
        "subtract" => "The difference of the inputs, element-wise.",
        "tan" => "The tangent, element-wise.",
        "tanh" => "The hyperbolic tangent, element-wise.",
        "trunc" => "The input with its fractional part dropped, element-wise.",
        "vecdot" => "The vector dot product of two arrays.",
        "vecmat" => "The vector-matrix product of two arrays.",
        _ => "A NumPy universal function.",
    }
}
