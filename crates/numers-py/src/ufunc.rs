//! `numers.add`, `numers.sin`, ...: NumPy's ufunc objects on the core [`Ufunc`], with `out=`,
//! `where=`, `casting=`, `dtype=` and the `reduce`/`accumulate`/`outer`/`at` methods.
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use numers::reduce::{ReduceOptions, Reduction};
use numers::ufunc::Ufunc;
use numers::{Array, Casting, DType};

use crate::array::{PyArray, no_loop, result, ufunc_with};
use crate::convert::to_array;
use crate::dtype::to_dtype;
use crate::error::guard;
use crate::scalar::{Operand, infer};

type Obj<'py> = Bound<'py, PyAny>;

#[pyclass(name = "ufunc", module = "numers", frozen)]
pub struct PyUfunc(Ufunc);

/// Every ufunc by its NumPy name (`numers/__init__.py` puts them in the module).
#[pyfunction]
pub fn _ufuncs(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for &op in Ufunc::ALL {
        d.set_item(name(op), PyUfunc(op))?;
    }
    Ok(d)
}

fn name(op: Ufunc) -> &'static str {
    op.name().to_str().expect("ufunc names are ASCII")
}

/// `out=`: an array or a 1-tuple of one.
fn out_of(out: Option<Obj<'_>>) -> PyResult<Option<Bound<'_, PyArray>>> {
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

fn mask_of(w: Option<&Obj<'_>>) -> PyResult<Option<Array>> {
    match w {
        Some(w) if !w.is_none() && !w.is(&*pyo3::types::PyBool::new(w.py(), true)) => {
            Ok(Some(to_array(w, Some(DType::Bool))?.0))
        }
        _ => Ok(None),
    }
}

fn casting_of(s: &str) -> PyResult<Casting> {
    Casting::parse(s).map_err(|_| {
        PyValueError::new_err(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind', or 'unsafe'",
        )
    })
}

fn dtype_of(d: Option<&Obj<'_>>) -> PyResult<Option<DType>> {
    d.filter(|d| !d.is_none()).map(to_dtype).transpose()
}

/// A weak-or-strong operand of `outer`/`at`, or the ufunc's `TypeError`.
fn operand(op: Ufunc, obj: &Obj<'_>) -> PyResult<Operand> {
    Operand::of(obj)?.ok_or_else(|| no_loop(op, &[]))
}

#[derive(FromPyObject)]
pub enum AxisArg {
    One(isize),
    Many(Vec<isize>),
}

#[pymethods]
impl PyUfunc {
    #[getter]
    fn __name__(&self) -> &'static str {
        name(self.0)
    }

    #[getter]
    fn nin(&self) -> usize {
        self.0.inputs()
    }

    #[getter]
    fn nout(&self) -> usize {
        1
    }

    #[getter]
    fn nargs(&self) -> usize {
        self.0.inputs() + 1
    }

    fn __repr__(&self) -> String {
        format!("<ufunc '{}'>", name(self.0))
    }

    #[pyo3(signature = (*args, out=None, r#where=None, casting="same_kind", dtype=None))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        out: Option<Obj<'py>>,
        r#where: Option<Obj<'py>>,
        casting: &str,
        dtype: Option<Obj<'py>>,
    ) -> PyResult<Py<PyAny>> {
        let nin = self.0.inputs();
        let mut args: Vec<Obj<'py>> = args.iter().collect();
        let mut out = out;
        if args.len() == nin + 1 && out.as_ref().is_none_or(|o| o.is_none()) {
            out = args.pop();
        }
        if args.len() != nin {
            return Err(PyTypeError::new_err(format!(
                "{}() takes from {nin} to {} positional arguments but {} were given",
                name(self.0),
                nin + 1,
                args.len()
            )));
        }
        let refs: Vec<&Obj<'py>> = args.iter().collect();
        let mask = mask_of(r#where.as_ref())?;
        let done = ufunc_with(
            py,
            self.0,
            &refs,
            out_of(out)?,
            mask.as_ref(),
            casting_of(casting)?,
            dtype_of(dtype.as_ref())?,
        )?;
        done.ok_or_else(|| no_loop(self.0, &[]))
    }

    /// `ufunc.reduce`: only the ufuncs that are core reductions (`add`, `multiply`, `maximum`,
    /// `minimum`, `fmax`, `fmin`, the bitwise ones, `logical_and/or/xor`).
    #[pyo3(signature = (array, axis=Some(AxisArg::One(0)), dtype=None, out=None, keepdims=false, initial=None, r#where=None))]
    #[allow(clippy::too_many_arguments)]
    fn reduce<'py>(
        &self,
        py: Python<'py>,
        array: &Obj<'py>,
        axis: Option<AxisArg>,
        dtype: Option<Obj<'py>>,
        out: Option<Obj<'py>>,
        keepdims: bool,
        initial: Option<Obj<'py>>,
        r#where: Option<Obj<'py>>,
    ) -> PyResult<Py<PyAny>> {
        let what = match self.0 {
            Ufunc::Add => Reduction::Sum,
            Ufunc::Multiply => Reduction::Prod,
            Ufunc::Maximum => Reduction::Max,
            Ufunc::Minimum => Reduction::Min,
            Ufunc::Fmax => Reduction::Fmax,
            Ufunc::Fmin => Reduction::Fmin,
            Ufunc::BitwiseAnd => Reduction::BitwiseAnd,
            Ufunc::BitwiseOr => Reduction::BitwiseOr,
            Ufunc::BitwiseXor => Reduction::BitwiseXor,
            Ufunc::LogicalAnd => Reduction::All,
            Ufunc::LogicalOr => Reduction::Any,
            Ufunc::LogicalXor => Reduction::LogicalXor,
            op if op.inputs() == 1 => {
                return Err(PyValueError::new_err(
                    "reduce only supported for binary functions",
                ));
            }
            op => {
                return Err(PyNotImplementedError::new_err(format!(
                    "numers: {}.reduce is not implemented",
                    name(op)
                )));
            }
        };
        let a = to_array(array, None)?.0;
        let axes = axis.map(|a| match a {
            AxisArg::One(i) => vec![i],
            AxisArg::Many(v) => v,
        });
        let initial = match initial.filter(|i| !i.is_none()) {
            Some(i) => {
                Some(infer(&i)?.ok_or_else(|| PyTypeError::new_err("initial must be a number"))?)
            }
            None => None,
        };
        let (out, mask) = (out_of(out)?, mask_of(r#where.as_ref())?);
        let o = out.as_ref().map(|o| o.borrow().inner.clone());
        let opts = ReduceOptions {
            keepdims,
            dtype: dtype_of(dtype.as_ref())?,
            out: o.as_ref(),
            initial,
            where_: mask.as_ref(),
            ..Default::default()
        };
        let r = guard(py, name(self.0), || {
            numers::reduce::reduce_with(&a, what, axes.as_deref(), opts)
        })?;
        result(py, r, out)
    }

    #[pyo3(signature = (array, axis=0, dtype=None, out=None))]
    fn accumulate<'py>(
        &self,
        py: Python<'py>,
        array: &Obj<'py>,
        axis: isize,
        dtype: Option<Obj<'py>>,
        out: Option<Obj<'py>>,
    ) -> PyResult<Py<PyAny>> {
        if self.0.inputs() != 2 {
            return Err(PyValueError::new_err(
                "accumulate only supported for binary functions",
            ));
        }
        let a = to_array(array, None)?.0;
        let dtype = dtype_of(dtype.as_ref())?;
        let out = out_of(out)?;
        let o = out.as_ref().map(|o| o.borrow().inner.clone());
        let r = guard(py, name(self.0), || {
            self.0.accumulate(&a, axis, dtype, o.as_ref())
        })?;
        result(py, r, out)
    }

    #[pyo3(signature = (a, b, out=None))]
    fn outer<'py>(
        &self,
        py: Python<'py>,
        a: &Obj<'py>,
        b: &Obj<'py>,
        out: Option<Obj<'py>>,
    ) -> PyResult<Py<PyAny>> {
        if self.0.inputs() != 2 {
            return Err(PyValueError::new_err(
                "outer product only supported for binary functions",
            ));
        }
        let (x, y) = (operand(self.0, a)?, operand(self.0, b)?);
        let out = out_of(out)?;
        let o = out.as_ref().map(|o| o.borrow().inner.clone());
        let r = guard(py, name(self.0), || {
            self.0
                .outer_inputs(x.input(None), y.input(None), o.as_ref())
        })?;
        result(py, r, out)
    }

    #[pyo3(signature = (a, indices, b=None))]
    fn at<'py>(
        &self,
        py: Python<'py>,
        a: &Bound<'py, PyArray>,
        indices: &Obj<'py>,
        b: Option<Obj<'py>>,
    ) -> PyResult<()> {
        let target = a.borrow().inner.clone();
        let idx = to_array(indices, None)?.0;
        let b = b.map(|b| operand(self.0, &b)).transpose()?;
        guard(py, name(self.0), || {
            self.0
                .at_input(&target, &idx, b.as_ref().map(|b| b.input(None)))
        })
    }
}

fn pair(py: Python<'_>, (x, y): (Array, Array)) -> PyResult<Py<PyAny>> {
    Ok(
        PyTuple::new(py, [result(py, x, None)?, result(py, y, None)?])?
            .into_any()
            .unbind(),
    )
}

fn array_arg(obj: &Obj<'_>) -> PyResult<Array> {
    Operand::of(obj)?
        .ok_or_else(|| PyTypeError::new_err("unsupported operand"))?
        .to_array()
}

/// `numers.frexp(x)`: `(mantissa, exponent)`.
#[pyfunction]
pub fn frexp(x: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let a = array_arg(x)?;
    pair(
        x.py(),
        guard(x.py(), "frexp", || numers::ufunc::frexp(&a, None))?,
    )
}

/// `numers.modf(x)`: `(fractional, integral)` parts.
#[pyfunction]
pub fn modf(x: &Obj<'_>) -> PyResult<Py<PyAny>> {
    let a = array_arg(x)?;
    pair(
        x.py(),
        guard(x.py(), "modf", || numers::ufunc::modf(&a, None))?,
    )
}

/// `numers.ldexp(x1, x2)`: `x1 * 2**x2`.
#[pyfunction]
pub fn ldexp(x1: &Obj<'_>, x2: &Obj<'_>) -> PyResult<Py<PyAny>> {
    use numers::ufunc::Arg;
    let (a, b) = (array_arg(x1)?, array_arg(x2)?);
    let r = guard(x1.py(), "ldexp", || {
        numers::ufunc::ldexp(&[Arg::Array(&a), Arg::Array(&b)], None)
    })?;
    result(x1.py(), r, None)
}
