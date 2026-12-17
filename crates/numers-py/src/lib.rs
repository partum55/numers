//! `numers._numers`: the Python face of the `numers` core. Only `ffi` may use `unsafe`; every
//! other module forbids it.
#![deny(unsafe_code)]

mod array;
mod convert;
mod dtype;
mod error;
#[allow(unsafe_code)]
mod ffi;
mod methods;
mod options;
mod scalar;
mod ufunc;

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
    m.add_class::<ufunc::PyUfunc>()?;
    m.add_function(wrap_pyfunction!(ufunc::_ufuncs, m)?)?;
    m.add_function(wrap_pyfunction!(ufunc::frexp, m)?)?;
    m.add_function(wrap_pyfunction!(ufunc::modf, m)?)?;
    m.add_function(wrap_pyfunction!(ufunc::ldexp, m)?)?;
    m.add_function(wrap_pyfunction!(options::_geterr, m)?)?;
    m.add_function(wrap_pyfunction!(options::_seterr, m)?)?;
    m.add_function(wrap_pyfunction!(options::_get_printoptions, m)?)?;
    m.add_function(wrap_pyfunction!(options::_set_printoptions, m)?)?;
    m.add_function(wrap_pyfunction!(options::_array2string, m)?)?;
    Ok(())
}
