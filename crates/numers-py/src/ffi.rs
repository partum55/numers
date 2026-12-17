//! The only module with `unsafe`: PEP 3118 buffers both ways, `__array_interface__` import and
//! DLPack export. Every export counts itself on the storage it pins.

use std::any::Any;
use std::ffi::{c_int, c_void};
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};

use numers::{Array, DType, Order, Storage};

use crate::array::PyArray;
use crate::dtype::from_buffer_format;
use crate::error::unsupported;

/// What a buffer view of an Array holds until it is released: the array, which keeps the storage
/// alive, and the shape and strides the view points into.
struct Exported {
    array: Array,
    shape: Vec<ffi::Py_ssize_t>,
    strides: Vec<ffi::Py_ssize_t>,
}

#[pymethods]
impl PyArray {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let array = slf.borrow().inner.clone();
        let has = |want: c_int| flags & want == want;
        let (c, f) = (array.is_c_contiguous(), array.is_f_contiguous());
        if has(ffi::PyBUF_WRITABLE) && !array.is_writeable() {
            return Err(PyBufferError::new_err("buffer source array is read-only"));
        }
        if (has(ffi::PyBUF_C_CONTIGUOUS) || !has(ffi::PyBUF_STRIDES)) && !c {
            return Err(PyBufferError::new_err("ndarray is not C-contiguous"));
        }
        if has(ffi::PyBUF_F_CONTIGUOUS) && !f {
            return Err(PyBufferError::new_err("ndarray is not Fortran contiguous"));
        }
        if has(ffi::PyBUF_ANY_CONTIGUOUS) && !c && !f {
            return Err(PyBufferError::new_err("ndarray is not contiguous"));
        }
        let format = array
            .dtype()
            .buffer_format()
            .ok_or_else(|| PyBufferError::new_err("no buffer format for this dtype"))?;
        array.storage().retain_export();
        let exported = Box::new(Exported {
            shape: array
                .shape()
                .iter()
                .map(|&n| n as ffi::Py_ssize_t)
                .collect(),
            strides: array.strides().to_vec(),
            array,
        });
        let a = &exported.array;
        // SAFETY: CPython gives a Py_buffer to fill. Every pointer stored in it stays valid until
        // __releasebuffer__ frees `exported`: the bytes (its array holds the storage), the shape
        // and strides (its vectors) and the format (static). `obj` takes a new reference.
        unsafe {
            let v = &mut *view;
            v.buf = a.as_ptr().cast();
            v.len = a.nbytes() as ffi::Py_ssize_t;
            v.itemsize = a.itemsize() as ffi::Py_ssize_t;
            v.readonly = c_int::from(!a.is_writeable());
            v.ndim = a.ndim() as c_int;
            v.format = if has(ffi::PyBUF_FORMAT) {
                format.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            v.shape = if has(ffi::PyBUF_ND) {
                exported.shape.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            v.strides = if has(ffi::PyBUF_STRIDES) {
                exported.strides.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            v.suboffsets = ptr::null_mut();
            v.obj = slf.into_any().into_ptr();
            v.internal = Box::into_raw(exported).cast();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        // SAFETY: `internal` is the box that __getbuffer__ made for this view; CPython releases
        // each view once.
        let exported = unsafe { Box::from_raw((*view).internal.cast::<Exported>()) };
        exported.array.storage().release();
    }

    /// DLPack export, CPU only: a versioned `"dltensor_versioned"` capsule (with the read-only
    /// flag) for consumers that ask with `max_version >= (1, 0)`, else a legacy `"dltensor"`.
    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        slf: &Bound<'py, Self>,
        stream: Option<&Bound<'py, PyAny>>,
        max_version: Option<&Bound<'py, PyAny>>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let versioned = match max_version.filter(|v| !v.is_none()) {
            Some(v) => v.extract::<(u32, u32)>()?.0 >= 1,
            None => false,
        };
        if stream.is_some_and(|s| !s.is_none()) {
            return Err(PyValueError::new_err("stream must be None for CPU arrays"));
        }
        if dl_device.is_some_and(|d| d != (KDL_CPU, 0)) {
            return Err(PyBufferError::new_err("numers arrays live on the CPU"));
        }
        let a = slf.borrow().inner.clone();
        let array = if copy == Some(true) {
            a.copy(Order::C)
        } else {
            a
        };
        if !versioned && !array.is_writeable() {
            return Err(PyBufferError::new_err(
                "Cannot export readonly array since signalling readonly is unsupported by DLPack.",
            ));
        }
        let (code, bits) = match array.dtype() {
            DType::Bool => (6, 8),
            d if d.is_signed() => (0, d.size() * 8),
            d if d.is_unsigned() => (1, d.size() * 8),
            d if d.is_float() => (2, d.size() * 8),
            d if d.is_complex() => (5, d.size() * 8),
            d => return Err(unsupported(d.name())),
        };
        let item = array.itemsize() as isize;
        if array.strides().iter().any(|s| s % item != 0) {
            return Err(PyBufferError::new_err(
                "DLPack only supports strides which are a multiple of itemsize.",
            ));
        }
        if versioned {
            return export_versioned(slf.py(), array, code, bits as u8, copy == Some(true));
        }
        let mut dl = Box::new(DlPack {
            managed: DLManagedTensor {
                dl_tensor: DLTensor {
                    data: array.as_ptr().cast(),
                    device: DLDevice {
                        device_type: KDL_CPU,
                        device_id: 0,
                    },
                    ndim: array.ndim() as i32,
                    dtype: DLDataType {
                        code,
                        bits: bits as u8,
                        lanes: 1,
                    },
                    shape: ptr::null_mut(),
                    strides: ptr::null_mut(),
                    byte_offset: 0,
                },
                manager_ctx: ptr::null_mut(),
                deleter: Some(dl_delete),
            },
            shape: array.shape().iter().map(|&n| n as i64).collect(),
            strides: array.strides().iter().map(|&s| (s / item) as i64).collect(),
            array,
        });
        dl.managed.dl_tensor.shape = dl.shape.as_mut_ptr();
        dl.managed.dl_tensor.strides = dl.strides.as_mut_ptr();
        dl.array.storage().retain_export();
        let raw = Box::into_raw(dl);
        // SAFETY: `raw` is a live box; the capsule owns it until a consumer renames the capsule
        // and takes it, or the capsule's destructor deletes it.
        unsafe {
            (*raw).managed.manager_ctx = raw.cast();
            let tensor = NonNull::new_unchecked(ptr::addr_of_mut!((*raw).managed).cast::<c_void>());
            PyCapsule::new_with_pointer_and_destructor(
                slf.py(),
                tensor,
                c"dltensor",
                Some(dl_capsule_destructor),
            )
            .inspect_err(|_| dl_delete(ptr::addr_of_mut!((*raw).managed)))
        }
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        (KDL_CPU, 0)
    }
}

const KDL_CPU: i32 = 1;

#[repr(C)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// A DLPack export: the tensor that consumers see, and what its pointers point into.
struct DlPack {
    managed: DLManagedTensor,
    shape: Vec<i64>,
    strides: Vec<i64>,
    array: Array,
}

unsafe extern "C" fn dl_delete(managed: *mut DLManagedTensor) {
    // SAFETY: `manager_ctx` is the `DlPack` box that __dlpack__ made; DLPack calls the deleter
    // once.
    let dl = unsafe { Box::from_raw((*managed).manager_ctx.cast::<DlPack>()) };
    dl.array.storage().release();
}

unsafe extern "C" fn dl_capsule_destructor(capsule: *mut ffi::PyObject) {
    // SAFETY: CPython calls this with our capsule. A consumer that took the tensor renamed the
    // capsule to "used_dltensor" and calls the deleter itself; otherwise it is still ours.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule, c"dltensor".as_ptr()) == 1 {
            let managed = ffi::PyCapsule_GetPointer(capsule, c"dltensor".as_ptr());
            dl_delete(managed.cast());
        }
    }
}

#[repr(C)]
struct DLPackVersion {
    major: u32,
    minor: u32,
}

#[repr(C)]
struct DLManagedTensorVersioned {
    version: DLPackVersion,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    flags: u64,
    dl_tensor: DLTensor,
}

const DLPACK_FLAG_READ_ONLY: u64 = 1;
const DLPACK_FLAG_IS_COPIED: u64 = 2;

/// A DLPack 1.x export: unlike the legacy one, it can say that the tensor is read-only.
struct DlPackV {
    managed: DLManagedTensorVersioned,
    shape: Vec<i64>,
    strides: Vec<i64>,
    array: Array,
}

fn export_versioned(
    py: Python<'_>,
    array: Array,
    code: u8,
    bits: u8,
    copied: bool,
) -> PyResult<Bound<'_, PyCapsule>> {
    let item = array.itemsize() as isize;
    let mut flags = if array.is_writeable() {
        0
    } else {
        DLPACK_FLAG_READ_ONLY
    };
    if copied {
        flags |= DLPACK_FLAG_IS_COPIED;
    }
    let mut dl = Box::new(DlPackV {
        managed: DLManagedTensorVersioned {
            version: DLPackVersion { major: 1, minor: 0 },
            manager_ctx: ptr::null_mut(),
            deleter: Some(dlv_delete),
            flags,
            dl_tensor: DLTensor {
                data: array.as_ptr().cast(),
                device: DLDevice {
                    device_type: KDL_CPU,
                    device_id: 0,
                },
                ndim: array.ndim() as i32,
                dtype: DLDataType {
                    code,
                    bits,
                    lanes: 1,
                },
                shape: ptr::null_mut(),
                strides: ptr::null_mut(),
                byte_offset: 0,
            },
        },
        shape: array.shape().iter().map(|&n| n as i64).collect(),
        strides: array.strides().iter().map(|&s| (s / item) as i64).collect(),
        array,
    });
    dl.managed.dl_tensor.shape = dl.shape.as_mut_ptr();
    dl.managed.dl_tensor.strides = dl.strides.as_mut_ptr();
    dl.array.storage().retain_export();
    let raw = Box::into_raw(dl);
    // SAFETY: as in `__dlpack__`: `raw` is a live box that the capsule owns until a consumer
    // takes it (renaming the capsule) or the capsule's destructor deletes it.
    unsafe {
        (*raw).managed.manager_ctx = raw.cast();
        let tensor = NonNull::new_unchecked(ptr::addr_of_mut!((*raw).managed).cast::<c_void>());
        PyCapsule::new_with_pointer_and_destructor(
            py,
            tensor,
            c"dltensor_versioned",
            Some(dlv_capsule_destructor),
        )
        .inspect_err(|_| dlv_delete(ptr::addr_of_mut!((*raw).managed)))
    }
}

unsafe extern "C" fn dlv_delete(managed: *mut DLManagedTensorVersioned) {
    // SAFETY: `manager_ctx` is the `DlPackV` box that export_versioned made; called once.
    let dl = unsafe { Box::from_raw((*managed).manager_ctx.cast::<DlPackV>()) };
    dl.array.storage().release();
}

unsafe extern "C" fn dlv_capsule_destructor(capsule: *mut ffi::PyObject) {
    // SAFETY: CPython calls this with our capsule; a consumer that took the tensor renamed it.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule, c"dltensor_versioned".as_ptr()) == 1 {
            let managed = ffi::PyCapsule_GetPointer(capsule, c"dltensor_versioned".as_ptr());
            dlv_delete(managed.cast());
        }
    }
}

/// A zero-copy array on the PEP 3118 buffer of `obj`; `None` if it has none.
pub fn from_buffer(obj: &Bound<'_, PyAny>) -> PyResult<Option<Array>> {
    let Ok(buf) = PyUntypedBuffer::get(obj) else {
        // Not a buffer (or not one of strided items): try the next protocol.
        return Ok(None);
    };
    if buf.suboffsets().is_some() {
        return Err(unsupported("indirect buffers"));
    }
    let format = buf.format().to_str().unwrap_or("?");
    let dtype = from_buffer_format(format, buf.item_size())
        .ok_or_else(|| unsupported(format!("buffer format '{format}'")))?;
    let (shape, strides) = (buf.shape().to_vec(), buf.strides().to_vec());
    let (ptr, writeable) = (buf.buf_ptr().cast::<u8>(), !buf.readonly());
    on_memory(
        obj.py(),
        ptr,
        dtype,
        &shape,
        &strides,
        writeable,
        Box::new(buf),
    )
    .map(Some)
}

/// A zero-copy array on the `__array_interface__` (version 3) of `obj`; `None` if it has none.
pub fn from_interface(obj: &Bound<'_, PyAny>) -> PyResult<Option<Array>> {
    let Ok(iface) = obj.getattr("__array_interface__") else {
        return Ok(None);
    };
    let iface = iface.cast_into::<PyDict>()?;
    let get = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        iface
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("__array_interface__ has no '{key}'")))
    };
    let typestr: String = get("typestr")?.extract()?;
    let dtype = DType::parse(&typestr).map_err(|_| unsupported(&typestr))?;
    let shape: Vec<usize> = get("shape")?.extract()?;
    let strides: Vec<isize> = match iface.get_item("strides")?.filter(|s| !s.is_none()) {
        Some(s) => s.extract()?,
        None => numers::contiguous_strides(&shape, dtype.size(), Order::C)
            .map_err(|e| crate::error::to_py(obj.py(), e, "array"))?
            .to_vec(),
    };
    let (addr, readonly): (usize, bool) = get("data")?.extract()?;
    // `offset` applies only when `data` is `None` or a buffer, which numers does not take: an
    // address in `data` already points at element 0.
    let ptr = ptr::with_exposed_provenance_mut::<u8>(addr);
    let owner = Box::new(obj.clone().unbind());
    on_memory(obj.py(), ptr, dtype, &shape, &strides, !readonly, owner).map(Some)
}

/// An array on foreign memory: `ptr` is element 0, `owner` keeps the memory alive.
fn on_memory(
    py: Python<'_>,
    ptr: *mut u8,
    dtype: DType,
    shape: &[usize],
    strides: &[isize],
    writeable: bool,
    owner: Box<dyn Any + Send + Sync>,
) -> PyResult<Array> {
    let err = |e| crate::error::to_py(py, e, "array");
    if shape.contains(&0) {
        return Array::zeros(dtype, shape, Order::C).map_err(err);
    }
    let (mut lo, mut hi) = (0isize, 0isize);
    for (&n, &s) in shape.iter().zip(strides) {
        let end = (n as isize - 1) * s;
        if end < 0 { lo += end } else { hi += end }
    }
    let len = (hi - lo) as usize + dtype.size();
    let start = NonNull::new(ptr.wrapping_offset(lo))
        .ok_or_else(|| PyValueError::new_err("the buffer has a null pointer"))?;
    // SAFETY: the exporter promises `len` initialized bytes from `start` (the lowest address
    // any element reaches), writable unless it said read-only, for as long as `owner` (its
    // buffer view, or the object itself) lives, which the storage guarantees.
    let storage = Arc::new(unsafe { Storage::foreign(start, len, owner) });
    let offset = (-lo) as usize;
    if (ptr as usize).is_multiple_of(dtype.align())
        && strides.iter().all(|s| s % dtype.align() as isize == 0)
    {
        return Array::new(storage, offset, dtype, shape, strides, writeable).map_err(err);
    }
    // Unaligned items: see them as bytes and copy them to aligned memory.
    let bytes_shape: Vec<usize> = shape.iter().copied().chain([dtype.size()]).collect();
    let bytes_strides: Vec<isize> = strides.iter().copied().chain([1]).collect();
    let bytes = Array::new(
        storage,
        offset,
        DType::U8,
        &bytes_shape,
        &bytes_strides,
        false,
    )
    .map_err(err)?
    .copy(Order::C);
    let strides = numers::contiguous_strides(shape, dtype.size(), Order::C).map_err(err)?;
    bytes
        .view_with_dtype(dtype, 0, shape, &strides)
        .map_err(err)
}

/// Whether `obj` gives a writable PEP 3118 buffer.
pub fn buffer_writable(obj: &Bound<'_, PyAny>) -> bool {
    let mut view = MaybeUninit::<ffi::Py_buffer>::uninit();
    // SAFETY: a successful PyObject_GetBuffer fills `view`, which is released at once; a failed
    // one leaves an exception, which is cleared.
    unsafe {
        if ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), ffi::PyBUF_WRITABLE) == 0 {
            ffi::PyBuffer_Release(view.as_mut_ptr());
            true
        } else {
            ffi::PyErr_Clear();
            false
        }
    }
}
