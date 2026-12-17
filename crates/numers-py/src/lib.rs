//! `numers._numers`: the Python face of the `numers` core. Only `ffi` may use `unsafe`; every
//! other module forbids it.
#![deny(unsafe_code)]

mod array;
mod convert;
mod dtype;
mod error;
#[allow(unsafe_code)]
mod ffi;
mod scalar;

use pyo3::prelude::*;

#[pymodule]
fn _numers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<array::PyArray>()?;
    m.add_class::<array::Flags>()?;
    m.add_class::<dtype::PyDType>()?;
    m.add_function(wrap_pyfunction!(array::_ufunc, m)?)?;
    m.add_function(wrap_pyfunction!(array::_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(array::_divmod, m)?)?;
    m.add_function(wrap_pyfunction!(convert::_asarray, m)?)?;
    m.add_function(wrap_pyfunction!(convert::_frombytes, m)?)?;
    m.add_function(wrap_pyfunction!(convert::zeros, m)?)?;
    m.add_function(wrap_pyfunction!(convert::ones, m)?)?;
    m.add_function(wrap_pyfunction!(convert::empty, m)?)?;
    m.add_function(wrap_pyfunction!(convert::full, m)?)?;
    m.add_function(wrap_pyfunction!(convert::arange, m)?)?;
    m.add_function(wrap_pyfunction!(scalar::_register_scalars, m)?)?;
    m.add_function(wrap_pyfunction!(scalar::_scalar_value, m)?)?;
    m.add_function(wrap_pyfunction!(scalar::_scalar_str, m)?)?;
    Ok(())
}
