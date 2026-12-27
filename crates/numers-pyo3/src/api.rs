//! The table of C functions of the package numers, which passes arrays without the buffer protocol.

use std::mem::MaybeUninit;

use numers::exchange::{self, Api, CAPSULE, ERRSTATE, ErrApi, Shared, VERSION};
use numers::{Array, ErrState};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

use crate::to_pyerr;

/// The table; `None` if this numers has none of the version that this crate knows.
fn api(py: Python<'_>) -> Option<&'static Api> {
    static API: PyOnceLock<Option<&'static Api>> = PyOnceLock::new();
    *API.get_or_init(py, || {
        // SAFETY: a capsule of this name holds a table that starts with its version and is never
        // freed. Only one of our version has the rest as we know it.
        unsafe {
            let table = ffi::PyCapsule_Import(CAPSULE.as_ptr(), 0).cast::<Api>();
            if table.is_null() {
                ffi::PyErr_Clear();
                return None;
            }
            ((&raw const (*table).version).read() == VERSION).then(|| &*table)
        }
    })
}

/// The error state of the running context; `None` if this numers has no table that gives it.
pub fn state(py: Python<'_>) -> PyResult<Option<ErrState>> {
    static API: PyOnceLock<Option<&'static ErrApi>> = PyOnceLock::new();
    let api = *API.get_or_init(py, || {
        // SAFETY: as in `api`.
        unsafe {
            let table = ffi::PyCapsule_Import(ERRSTATE.as_ptr(), 0).cast::<ErrApi>();
            if table.is_null() {
                ffi::PyErr_Clear();
                return None;
            }
            ((&raw const (*table).version).read() == VERSION).then(|| &*table)
        }
    });
    let Some(api) = api else {
        return Ok(None);
    };
    // SAFETY: the GIL is held.
    match unsafe { (api.state)() } {
        exchange::FAILED => Err(PyErr::fetch(py)),
        bits => Ok(exchange::unpack(bits)),
    }
}

/// The array of `obj`, if it is a `numers.Array` that the table passes.
pub fn get(obj: Borrowed<'_, '_, PyAny>) -> PyResult<Option<Array>> {
    let Some(api) = api(obj.py()) else {
        return Ok(None);
    };
    if !std::ptr::addr_eq(obj.get_type().as_type_ptr(), api.array_type) {
        return Ok(None);
    }
    let mut shared = MaybeUninit::<Shared>::uninit();
    // SAFETY: the GIL is held, `obj` is exactly a `numers.Array`, and 1 says that `shared` is there.
    let shared = unsafe {
        if (api.get)(obj.as_ptr().cast(), shared.as_mut_ptr()) != 1 {
            return Ok(None);
        }
        shared.assume_init()
    };
    // SAFETY: nothing writes through a read-only array.
    let array = unsafe { shared.into_array(false) };
    array
        .map(Some)
        .map_err(|e| to_pyerr(obj.py(), e, "asarray"))
}

/// A `numers.Array` on the memory of `array`; `None` if the table does not pass it. A read-only one
/// has to go through the buffer protocol: its `base` is what keeps Python from making it writeable.
pub fn make<'py>(py: Python<'py>, array: &Array) -> PyResult<Option<Bound<'py, PyAny>>> {
    if !array.is_writeable() {
        return Ok(None);
    }
    let Some((api, shared)) = api(py).zip(Shared::new(array, false)) else {
        return Ok(None);
    };
    // SAFETY: the GIL is held. The result is a new reference, or null with an exception.
    unsafe {
        let made = exchange::make(api, shared).cast();
        Bound::from_owned_ptr_or_err(py, made).map(Some)
    }
}
