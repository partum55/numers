//! What tests/test_bridge.py calls to drive numers-pyo3 from Python.
#![forbid(unsafe_code)]

use numers::ufunc::{self, Ufunc};
use numers::{Array, DType, Order, linalg};
use numers_pyo3::{Arg, guard, to_python};
use pyo3::prelude::*;

type Out<'py> = PyResult<Bound<'py, PyAny>>;

/// The argument itself, back.
#[pyfunction]
fn echo(py: Python<'_>, a: Arg) -> Out<'_> {
    to_python(py, a.0)
}

/// A fresh array with the argument's elements.
#[pyfunction]
fn copy(py: Python<'_>, a: Arg) -> Out<'_> {
    to_python(py, a.0.copy(Order::C))
}

/// The address of the argument's first element, as Rust sees it.
#[pyfunction]
fn address(a: Arg) -> usize {
    a.0.as_ptr() as usize
}

fn binary(op: Ufunc, a: &Array, b: &Array) -> numers::Result<Array> {
    let args = [ufunc::Arg::Array(a), ufunc::Arg::Array(b)];
    Ok(ufunc::call(op, &args, None)?.array)
}

#[pyfunction]
fn add<'py>(py: Python<'py>, a: Arg, b: Arg) -> Out<'py> {
    to_python(py, guard(py, "add", || binary(Ufunc::Add, &a.0, &b.0))?)
}

#[pyfunction]
fn divide<'py>(py: Python<'py>, a: Arg, b: Arg) -> Out<'py> {
    to_python(
        py,
        guard(py, "divide", || binary(Ufunc::Divide, &a.0, &b.0))?,
    )
}

#[pyfunction]
fn solve<'py>(py: Python<'py>, a: Arg, b: Arg) -> Out<'py> {
    to_python(py, guard(py, "solve", || linalg::solve(&a.0, &b.0))?)
}

/// An array that Rust keeps while Python has it too.
#[pyclass]
struct Holder(Array);

#[pymethods]
impl Holder {
    #[new]
    fn new(n: usize) -> PyResult<Self> {
        let a = Array::zeros(DType::F64, &[n], Order::C);
        a.map(Holder)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    fn get<'py>(&self, py: Python<'py>) -> Out<'py> {
        to_python(py, self.0.clone())
    }

    fn values(&self) -> Vec<f64> {
        self.0.to_vec().expect("f64 elements")
    }
}

#[pymodule]
fn numers_pyo3_test(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(echo, m)?)?;
    m.add_function(wrap_pyfunction!(copy, m)?)?;
    m.add_function(wrap_pyfunction!(address, m)?)?;
    m.add_function(wrap_pyfunction!(add, m)?)?;
    m.add_function(wrap_pyfunction!(divide, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_class::<Holder>()
}
