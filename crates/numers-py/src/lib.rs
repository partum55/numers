//! `numers._numers`: the Python face of the `numers` core. Only `ffi` may use `unsafe`; every
//! other module forbids it.
#![deny(unsafe_code)]

mod array;
mod convert;
mod create;
mod dtype;
mod error;
#[allow(unsafe_code)]
mod ffi;
mod math;
mod methods;
mod options;
mod scalar;
mod shape;
mod stats;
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
    m.add_function(wrap_pyfunction!(shape::_join, m)?)?;
    m.add_function(wrap_pyfunction!(shape::_split, m)?)?;
    m.add_function(wrap_pyfunction!(shape::unstack, m)?)?;
    m.add_function(wrap_pyfunction!(shape::expand_dims, m)?)?;
    m.add_function(wrap_pyfunction!(shape::moveaxis, m)?)?;
    m.add_function(wrap_pyfunction!(shape::rollaxis, m)?)?;
    m.add_function(wrap_pyfunction!(shape::flip, m)?)?;
    m.add_function(wrap_pyfunction!(shape::rot90, m)?)?;
    m.add_function(wrap_pyfunction!(shape::broadcast_to, m)?)?;
    m.add_function(wrap_pyfunction!(shape::broadcast_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(shape::roll, m)?)?;
    m.add_function(wrap_pyfunction!(shape::tile, m)?)?;
    m.add_function(wrap_pyfunction!(shape::_atleast, m)?)?;
    m.add_function(wrap_pyfunction!(shape::append, m)?)?;
    m.add_function(wrap_pyfunction!(shape::delete, m)?)?;
    m.add_function(wrap_pyfunction!(shape::insert, m)?)?;
    m.add_function(wrap_pyfunction!(shape::resize, m)?)?;
    m.add_function(wrap_pyfunction!(shape::trim_zeros, m)?)?;
    m.add_function(wrap_pyfunction!(shape::_where, m)?)?;
    m.add_function(wrap_pyfunction!(create::_like, m)?)?;
    m.add_function(wrap_pyfunction!(create::_space, m)?)?;
    m.add_function(wrap_pyfunction!(create::eye, m)?)?;
    m.add_function(wrap_pyfunction!(create::identity, m)?)?;
    m.add_function(wrap_pyfunction!(create::tri, m)?)?;
    m.add_function(wrap_pyfunction!(create::_offset, m)?)?;
    m.add_function(wrap_pyfunction!(create::vander, m)?)?;
    m.add_function(wrap_pyfunction!(create::meshgrid, m)?)?;
    m.add_function(wrap_pyfunction!(create::indices, m)?)?;
    m.add_function(wrap_pyfunction!(create::tril_indices, m)?)?;
    m.add_function(wrap_pyfunction!(create::triu_indices, m)?)?;
    m.add_function(wrap_pyfunction!(create::tril_indices_from, m)?)?;
    m.add_function(wrap_pyfunction!(create::triu_indices_from, m)?)?;
    m.add_function(wrap_pyfunction!(create::diag_indices, m)?)?;
    m.add_function(wrap_pyfunction!(create::diag_indices_from, m)?)?;
    m.add_function(wrap_pyfunction!(create::_window, m)?)?;
    m.add_function(wrap_pyfunction!(stats::_nan, m)?)?;
    m.add_function(wrap_pyfunction!(stats::_nanarg, m)?)?;
    m.add_function(wrap_pyfunction!(stats::_nancum, m)?)?;
    m.add_function(wrap_pyfunction!(stats::_cumulative, m)?)?;
    m.add_function(wrap_pyfunction!(stats::_median, m)?)?;
    m.add_function(wrap_pyfunction!(stats::_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(stats::average, m)?)?;
    m.add_function(wrap_pyfunction!(math::_compare, m)?)?;
    m.add_function(wrap_pyfunction!(math::_unary, m)?)?;
    m.add_function(wrap_pyfunction!(math::iscomplexobj, m)?)?;
    m.add_function(wrap_pyfunction!(math::isrealobj, m)?)?;
    m.add_function(wrap_pyfunction!(math::real_if_close, m)?)?;
    m.add_function(wrap_pyfunction!(math::nan_to_num, m)?)?;
    m.add_function(wrap_pyfunction!(math::unwrap, m)?)?;
    m.add_function(wrap_pyfunction!(math::diff, m)?)?;
    m.add_function(wrap_pyfunction!(math::ediff1d, m)?)?;
    m.add_function(wrap_pyfunction!(math::gradient, m)?)?;
    m.add_function(wrap_pyfunction!(math::trapezoid, m)?)?;
    m.add_function(wrap_pyfunction!(math::convolve, m)?)?;
    m.add_function(wrap_pyfunction!(math::correlate, m)?)?;
    m.add_function(wrap_pyfunction!(math::interp, m)?)?;
    m.add_function(wrap_pyfunction!(math::cov, m)?)?;
    m.add_function(wrap_pyfunction!(math::corrcoef, m)?)?;
    m.add_function(wrap_pyfunction!(math::digitize, m)?)?;
    m.add_function(wrap_pyfunction!(math::histogram, m)?)?;
    m.add_function(wrap_pyfunction!(math::histogram_bin_edges, m)?)?;
    m.add_function(wrap_pyfunction!(math::_histogramdd, m)?)?;
    Ok(())
}
