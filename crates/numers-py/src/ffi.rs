//! The only module with `unsafe`: PEP 3118 buffers both ways, `__array_interface__` import and
//! DLPack both ways. Every export counts itself on the storage it pins.

use std::any::Any;
use std::ffi::{CStr, CString, c_int, c_void};
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyCapsule, PyDict, PyList, PyMemoryView, PySlice, PyTuple};

use numers::exchange::{Api, CAPSULE, ERRSTATE, ErrApi, FAILED, Shared, VERSION, pack};
use numers::index::IndexItem;
use numers::ma::{MaskedArray, Operand};
use numers::memmap::NewNpy;
use numers::nditer::{IterOptions, Nested, OpSpec};
use numers::ufunc::Ufunc;
use numers::{Array, ArrayMut, DType, MapMode, NdIter, Order, Storage};

use crate::array::PyArray;
use crate::convert::sized;
use crate::dtype::from_buffer_format;
use crate::error::{guard, unsupported};

/// What a buffer view of an Array holds until it is released: the array, which keeps the storage
/// alive, and the shape and strides the view points into.
struct Exported {
    array: Array,
    shape: Vec<ffi::Py_ssize_t>,
    strides: Vec<ffi::Py_ssize_t>,
    format: CString,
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
        // What another library writes into the copy of a field would be lost.
        let writeable = array.is_writeable() && !array.storage().is_linked();
        if has(ffi::PyBUF_WRITABLE) && !writeable {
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
        // NumPy reads `3x` as a record without fields; without a buffer it asks for the array
        // interface, which says `|V3`.
        let format = Some(array.dtype())
            .filter(|d| !holds_void(*d))
            .and_then(|d| d.pep3118().ok())
            .and_then(|f| CString::new(f).ok())
            .ok_or_else(|| {
                let d = array.dtype();
                PyBufferError::new_err(format!("cannot include dtype '{d}' in a buffer"))
            })?;
        array.storage().retain_export();
        let exported = Box::new(Exported {
            shape: array
                .shape()
                .iter()
                .map(|&n| n as ffi::Py_ssize_t)
                .collect(),
            strides: match () {
                // Along an axis of one element any stride is right; NumPy shows the usual one.
                _ if c || f => {
                    let order = if c && !has(ffi::PyBUF_F_CONTIGUOUS) || !f {
                        numers::Order::C
                    } else {
                        numers::Order::F
                    };
                    numers::contiguous_strides(array.shape(), array.itemsize(), order)
                        .map_err(|e| crate::error::to_py(slf.py(), e, "buffer"))?
                        .to_vec()
                }
                _ => array.strides().to_vec(),
            },
            format,
            array,
        });
        let a = &exported.array;
        // SAFETY: CPython gives a Py_buffer to fill. Every pointer stored in it stays valid until
        // __releasebuffer__ frees `exported`: the bytes (its array holds the storage), the shape
        // and strides (its vectors) and the format (its string). `obj` takes a new reference.
        unsafe {
            let v = &mut *view;
            v.buf = a.as_ptr().cast();
            v.len = a.nbytes() as ffi::Py_ssize_t;
            v.itemsize = a.itemsize() as ffi::Py_ssize_t;
            v.readonly = c_int::from(!writeable);
            // Without a shape there are no axes: `hashlib` refuses a buffer that has two.
            v.ndim = if has(ffi::PyBUF_ND) {
                a.ndim() as c_int
            } else {
                0
            };
            v.format = if has(ffi::PyBUF_FORMAT) {
                exported.format.as_ptr().cast_mut()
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
        copy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let copy = match copy.filter(|c| !c.is_none()) {
            Some(c) => Some(c.is_truthy()?),
            None => None,
        };
        let versioned = match max_version.filter(|v| !v.is_none()) {
            Some(v) => v.extract::<(u32, u32)>()?.0 >= 1,
            None => false,
        };
        if stream.is_some_and(|s| !s.is_none()) {
            return Err(PyValueError::new_err("NumPy only supports stream=None."));
        }
        if dl_device.is_some_and(|d| d != (KDL_CPU, 0)) {
            return Err(PyBufferError::new_err("numers arrays live on the CPU"));
        }
        let a = slf.borrow().inner.clone();
        let array = if copy == Some(true) {
            guard(slf.py(), "copy", || a.try_copy(Order::C))?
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
            d => {
                return Err(PyBufferError::new_err(format!(
                    "DLPack only supports numbers, not dtype '{d}'"
                )));
            }
        };
        let item = array.itemsize() as isize;
        let mut axes = array.shape().iter().zip(array.strides());
        // Such are the strides of the field that a linked copy is of.
        if array.storage().is_linked() || axes.any(|(&n, s)| n > 1 && s % item != 0) {
            return Err(PyBufferError::new_err(
                "DLPack only supports strides which are a multiple of itemsize.",
            ));
        }
        let (py, bits) = (slf.py(), bits as u8);
        if !versioned {
            return export(py, array, code, bits, |dl_tensor| DLManagedTensor {
                dl_tensor,
                manager_ctx: ptr::null_mut(),
                deleter: Some(delete::<DLManagedTensor>),
            });
        }
        let mut flags = if array.is_writeable() {
            0
        } else {
            DLPACK_FLAG_READ_ONLY
        };
        if copy == Some(true) {
            flags |= DLPACK_FLAG_IS_COPIED;
        }
        export(py, array, code, bits, |dl_tensor| {
            DLManagedTensorVersioned {
                version: DLPackVersion { major: 1, minor: 0 },
                manager_ctx: ptr::null_mut(),
                deleter: Some(delete::<DLManagedTensorVersioned>),
                flags,
                dl_tensor,
            }
        })
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        (KDL_CPU, 0)
    }
}

/// [`Api::get`]: the elements of `obj` for an extension module.
unsafe extern "C" fn api_get(obj: *mut c_void, out: *mut Shared) -> c_int {
    // SAFETY: the caller holds the GIL, and `obj` is a borrowed `numers.Array`.
    let obj = unsafe { Bound::from_borrowed_ptr(Python::assume_attached(), obj.cast()) };
    // SAFETY: as above.
    let Ok(a) = (unsafe { obj.cast_unchecked::<PyArray>() }).try_borrow() else {
        return 0;
    };
    // The copy of a field, which other libraries may only read: the buffer protocol says so.
    if a.inner.storage().is_linked() {
        return 0;
    }
    match Shared::new(&a.inner, true) {
        Some(shared) => {
            // SAFETY: the caller gives a place for one.
            unsafe { out.write(shared) };
            1
        }
        None => 0,
    }
}

/// [`Api::make`]: a `numers.Array` on the memory of an extension module.
unsafe extern "C" fn api_make(shared: *mut Shared) -> *mut c_void {
    // SAFETY: the caller holds the GIL, and gives `shared` away.
    let (py, shared) = unsafe { (Python::assume_attached(), shared.read()) };
    // SAFETY: numers-pyo3 gives only arrays away that nothing else in Rust reaches.
    let made = unsafe { shared.into_array(true) }
        .map_err(|e| crate::error::to_py(py, e, "asarray"))
        .and_then(|a| Bound::new(py, PyArray::new(a)));
    match made {
        Ok(a) => a.into_ptr().cast(),
        Err(e) => {
            e.restore(py);
            ptr::null_mut()
        }
    }
}

/// The capsule by which numers-pyo3 opens and makes arrays, without the buffer protocol.
pub fn api(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    static API: PyOnceLock<Api> = PyOnceLock::new();
    let api = API.get_or_init(py, || Api {
        version: VERSION,
        array_type: py.get_type::<PyArray>().as_type_ptr().cast(),
        get: api_get,
        make: api_make,
    });
    // SAFETY: the table and the name are static, so that the capsule needs no destructor.
    unsafe {
        let table = ptr::from_ref(api).cast_mut().cast();
        Bound::from_owned_ptr_or_err(py, ffi::PyCapsule_New(table, CAPSULE.as_ptr(), None))
    }
}

/// [`ErrApi::state`]
unsafe extern "C" fn api_state() -> u32 {
    // SAFETY: the caller holds the GIL.
    let py = unsafe { Python::assume_attached() };
    crate::options::err_state(py).map_or_else(
        |e| {
            e.restore(py);
            FAILED
        },
        pack,
    )
}

/// The capsule by which numers-pyo3 reads the error state, without a call of `numers.geterr`.
pub fn err_api(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    static API: ErrApi = ErrApi {
        version: VERSION,
        state: api_state,
    };
    // SAFETY: as in `api`.
    unsafe {
        let table = ptr::from_ref(&API).cast_mut().cast();
        Bound::from_owned_ptr_or_err(py, ffi::PyCapsule_New(table, ERRSTATE.as_ptr(), None))
    }
}

/// Whether elements are raw bytes or records with such a field.
fn holds_void(d: DType) -> bool {
    d.is_opaque()
        || d.fields()
            .is_some_and(|l| l.fields().iter().any(|f| holds_void(f.dtype)))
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

/// Either version of DLPack's managed tensor.
trait Managed: 'static {
    /// The name of the capsule, until a consumer takes the tensor.
    const NAME: &'static CStr;
    fn tensor(&mut self) -> &mut DLTensor;
    fn context(&mut self) -> &mut *mut c_void;
}

impl Managed for DLManagedTensor {
    const NAME: &'static CStr = c"dltensor";
    fn tensor(&mut self) -> &mut DLTensor {
        &mut self.dl_tensor
    }
    fn context(&mut self) -> &mut *mut c_void {
        &mut self.manager_ctx
    }
}

impl Managed for DLManagedTensorVersioned {
    const NAME: &'static CStr = c"dltensor_versioned";
    fn tensor(&mut self) -> &mut DLTensor {
        &mut self.dl_tensor
    }
    fn context(&mut self) -> &mut *mut c_void {
        &mut self.manager_ctx
    }
}

/// A DLPack export: the tensor that consumers see, and what its pointers point into.
struct Export<T> {
    managed: T,
    shape: Vec<i64>,
    strides: Vec<i64>,
    array: Array,
}

/// A capsule with the tensor of `array`, which `wrap` puts in its managed form.
fn export<'py, T: Managed>(
    py: Python<'py>,
    array: Array,
    code: u8,
    bits: u8,
    wrap: impl FnOnce(DLTensor) -> T,
) -> PyResult<Bound<'py, PyCapsule>> {
    let item = array.itemsize() as isize;
    let managed = wrap(DLTensor {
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
    });
    let mut dl = Box::new(Export {
        managed,
        shape: array.shape().iter().map(|&n| n as i64).collect(),
        strides: array.strides().iter().map(|&s| (s / item) as i64).collect(),
        array,
    });
    dl.managed.tensor().shape = dl.shape.as_mut_ptr();
    dl.managed.tensor().strides = dl.strides.as_mut_ptr();
    dl.array.storage().retain_export();
    let raw = Box::into_raw(dl);
    // SAFETY: `raw` is a live box; the capsule owns it until a consumer renames the capsule
    // and takes it, or the capsule's destructor deletes it.
    unsafe {
        *(*raw).managed.context() = raw.cast();
        let tensor = NonNull::new_unchecked(ptr::addr_of_mut!((*raw).managed).cast::<c_void>());
        PyCapsule::new_with_pointer_and_destructor(py, tensor, T::NAME, Some(destroy::<T>))
            .inspect_err(|_| delete::<T>(ptr::addr_of_mut!((*raw).managed)))
    }
}

unsafe extern "C" fn delete<T: Managed>(managed: *mut T) {
    // SAFETY: the context is the `Export<T>` box that `export` made; DLPack calls the deleter
    // once.
    let dl = unsafe { Box::from_raw((*(*managed).context()).cast::<Export<T>>()) };
    dl.array.storage().release();
}

unsafe extern "C" fn destroy<T: Managed>(capsule: *mut ffi::PyObject) {
    // SAFETY: CPython calls this with our capsule. A consumer that took the tensor renamed the
    // capsule and calls the deleter itself; otherwise it is still ours.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule, T::NAME.as_ptr()) == 1 {
            delete::<T>(ffi::PyCapsule_GetPointer(capsule, T::NAME.as_ptr()).cast());
        }
    }
}

// numers keeps writes away from memory that safe Rust code shares. Python shares its arrays with
// NumPy and other objects as a matter of course, so these pass NumPy's behaviour on: a write
// reaches every view. The kernels copy a source that overlaps their destination, nothing here
// keeps a slice of elements while another call writes, and two Python threads that write one
// array race, as they do in NumPy.

/// Write access to an array of Python's.
pub fn shared_mut(a: &Array) -> ArrayMut<'_> {
    // SAFETY: see above.
    unsafe { a.writer_shared() }
}

pub fn nditer(specs: Vec<OpSpec>, options: &IterOptions) -> numers::Result<NdIter> {
    // SAFETY: see above.
    unsafe { NdIter::new(specs, options) }
}

pub fn nested_iters(
    specs: Vec<OpSpec>,
    axes: &[Vec<isize>],
    options: &IterOptions,
) -> numers::Result<Nested> {
    // SAFETY: see above.
    unsafe { numers::nditer::nested(specs, axes, options) }
}

pub fn masked_inplace(x: &mut MaskedArray, op: Ufunc, b: Operand<'_>) -> numers::Result<()> {
    // SAFETY: see above.
    unsafe { x.apply_inplace_shared(op, b) }
}

/// `x[key] = value`, where `masked_key` says that `key` came from a masked array.
pub fn masked_set(
    x: &mut MaskedArray,
    key: &[IndexItem],
    value: Option<&MaskedArray>,
    masked_key: bool,
) -> numers::Result<()> {
    // SAFETY: see above.
    unsafe {
        match value {
            Some(v) if masked_key => x.set_by_masked_key_shared(key, v),
            _ => x.set_shared(key, value),
        }
    }
}

pub fn masked_putmask(
    x: &mut MaskedArray,
    cond: &MaskedArray,
    values: &MaskedArray,
) -> numers::Result<()> {
    // SAFETY: see above.
    unsafe { x.putmask_shared(cond, values) }
}

/// The start, stop and step of a slice, a missing one as the end that it stands for: `isize::MAX`
/// or `isize::MIN` where that is the last one.
pub fn slice_parts(s: &Bound<'_, PySlice>) -> PyResult<[isize; 3]> {
    let (mut start, mut stop, mut step) = (0, 0, 0);
    // SAFETY: `s` is a slice, and the three places are valid.
    match unsafe { ffi::PySlice_Unpack(s.as_ptr(), &mut start, &mut stop, &mut step) } {
        0 => Ok([start, stop, step]),
        _ => Err(PyErr::fetch(s.py())),
    }
}

/// How many references `obj` has.
pub fn refcount(obj: &Bound<'_, PyAny>) -> isize {
    // SAFETY: `obj` is a live object and the thread is attached to the interpreter.
    unsafe { ffi::Py_REFCNT(obj.as_ptr()) as isize }
}

/// A tensor taken over from a DLPack capsule; dropping it calls the producer's deleter, once.
enum Imported {
    Legacy(NonNull<DLManagedTensor>),
    Versioned(NonNull<DLManagedTensorVersioned>),
}

// SAFETY: the tensor is only read here, and its deleter only runs in `drop`, attached to the
// interpreter as DLPack's Python protocol asks.
unsafe impl Send for Imported {}
unsafe impl Sync for Imported {}

impl Drop for Imported {
    fn drop(&mut self) {
        // Deleters may free Python objects. While the interpreter shuts down, leaking is safer.
        Python::try_attach(|_| {
            // SAFETY: the tensor is ours since the capsule was renamed, and this is the only call.
            unsafe {
                match *self {
                    Imported::Legacy(t) => {
                        if let Some(delete) = (*t.as_ptr()).deleter {
                            delete(t.as_ptr());
                        }
                    }
                    Imported::Versioned(t) => {
                        if let Some(delete) = (*t.as_ptr()).deleter {
                            delete(t.as_ptr());
                        }
                    }
                }
            }
        });
    }
}

/// The dtype, shape and strides (in bytes) of an imported tensor, if numers can hold it.
fn tensor_layout(t: &DLTensor) -> PyResult<(DType, Vec<usize>, Vec<isize>)> {
    let bad = |what: &str| PyBufferError::new_err(format!("{what} in DLTensor."));
    if t.device.device_type != KDL_CPU {
        return Err(bad("Unsupported device"));
    }
    if t.dtype.lanes != 1 {
        return Err(bad("Unsupported lanes"));
    }
    let kind = match t.dtype.code {
        0 => 'i',
        1 => 'u',
        2 => 'f',
        5 => 'c',
        6 => 'b',
        _ => return Err(bad("Unsupported dtype")),
    };
    let dtype = DType::parse(&format!("{kind}{}", t.dtype.bits / 8))
        .ok()
        .filter(|_| t.dtype.bits.is_multiple_of(8))
        .ok_or_else(|| bad("Unsupported dtype"))?;
    let ndim = usize::try_from(t.ndim)
        .ok()
        .filter(|&n| n <= numers::MAX_NDIM && (n == 0 || !t.shape.is_null()))
        .ok_or_else(|| bad("Unsupported number of dimensions"))?;
    let read = |p: *const i64| -> Vec<i64> {
        // SAFETY: DLPack promises `ndim` items at `shape`, and at `strides` unless that is null;
        // neither is null here unless `ndim` is 0.
        (0..ndim).map(|i| unsafe { *p.add(i) }).collect()
    };
    let shape = read(t.shape)
        .into_iter()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| bad("Negative dimension"))?;
    let strides = if t.strides.is_null() {
        numers::contiguous_strides(&shape, dtype.size(), Order::C)
            .map_err(|_| bad("Too large shape"))?
            .to_vec()
    } else {
        read(t.strides)
            .into_iter()
            .map(|s| isize::try_from(s).ok()?.checked_mul(dtype.size() as isize))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| bad("Too large strides"))?
    };
    // `on_memory` adds these up without checks.
    let reach = shape
        .iter()
        .zip(&strides)
        .try_fold(dtype.size(), |sum, (&n, s)| {
            sum.checked_add(n.saturating_sub(1).checked_mul(s.unsigned_abs())?)
        });
    if !shape.contains(&0) && reach.is_none_or(|r| isize::try_from(r).is_err()) {
        return Err(bad("Too large shape"));
    }
    Ok((dtype, shape, strides))
}

/// A zero-copy array on the tensor of a DLPack capsule, which is used up. Read-only if the
/// producer says so, or cannot say (a legacy capsule), as in NumPy.
pub fn from_dlpack_capsule(capsule: &Bound<'_, PyAny>) -> PyResult<Array> {
    let py = capsule.py();
    let tensor = |name: &std::ffi::CStr| -> Option<NonNull<c_void>> {
        // SAFETY: both calls take any object; the pointer is asked for under its own name.
        unsafe {
            if ffi::PyCapsule_IsValid(capsule.as_ptr(), name.as_ptr()) != 1 {
                return None;
            }
            NonNull::new(ffi::PyCapsule_GetPointer(capsule.as_ptr(), name.as_ptr()))
        }
    };
    let (owner, used) = if let Some(t) = tensor(c"dltensor_versioned") {
        (
            Ok(t.cast::<DLManagedTensorVersioned>()),
            c"used_dltensor_versioned",
        )
    } else if let Some(t) = tensor(c"dltensor") {
        (Err(t.cast::<DLManagedTensor>()), c"used_dltensor")
    } else {
        return Err(PyValueError::new_err(
            "__dlpack__() must return an unused capsule named 'dltensor' or 'dltensor_versioned'",
        ));
    };
    // SAFETY: an unused capsule holds a live tensor of the type its name says. The version comes
    // first in every version; the rest is read only if this is a version with our layout.
    let (dl, readonly) = unsafe {
        match owner {
            Ok(t) if (*t.as_ptr()).version.major != 1 => {
                return Err(PyBufferError::new_err(
                    "from_dlpack(): the exported DLPack major version is not supported",
                ));
            }
            Ok(t) => {
                let t = &*t.as_ptr();
                (&t.dl_tensor, t.flags & DLPACK_FLAG_READ_ONLY != 0)
            }
            Err(t) => (&(*t.as_ptr()).dl_tensor, true),
        }
    };
    // Until the capsule is renamed, its own destructor deletes the tensor if this fails.
    let (dtype, shape, strides) = tensor_layout(dl)?;
    let ptr = dl.data.cast::<u8>().wrapping_add(dl.byte_offset as usize);
    // SAFETY: `capsule` is a capsule, and the new name is static.
    if unsafe { ffi::PyCapsule_SetName(capsule.as_ptr(), used.as_ptr()) } != 0 {
        return Err(PyErr::fetch(py));
    }
    let owner = match owner {
        Ok(t) => Imported::Versioned(t),
        Err(t) => Imported::Legacy(t),
    };
    on_memory(py, ptr, dtype, &shape, &strides, !readonly, Box::new(owner))
}

/// A zero-copy array on the PEP 3118 buffer of `obj`; `None` if it has none.
pub fn from_buffer(obj: &Bound<'_, PyAny>) -> PyResult<Option<Array>> {
    let mut scalar = None; // the format and item size of a 0-d buffer
    let mut record = None; // the dtype of ctypes structures and unions
    let buf = match PyUntypedBuffer::get(obj) {
        Ok(buf) => buf,
        // ctypes objects leave out the strides, which a memoryview fills in. 0-d ones leave out the
        // shape too, so their one item is read as bytes.
        Err(e) if e.is_instance_of::<PyBufferError>(obj.py()) => {
            let Ok(mut view) = PyMemoryView::from(obj).map(Bound::into_any) else {
                return Ok(None);
            };
            record = crate::dtype::ctypes_record(obj)?;
            if view.getattr("ndim")?.extract::<usize>()? == 0 {
                scalar = Some((
                    view.getattr("format")?.extract::<String>()?,
                    view.getattr("itemsize")?.extract::<usize>()?,
                ));
                view = view.call_method1("cast", ("B",))?;
            }
            match PyUntypedBuffer::get(&view) {
                Ok(buf) => buf,
                Err(_) => return Ok(None),
            }
        }
        // Not a buffer: try the next protocol.
        Err(_) => return Ok(None),
    };
    if buf.suboffsets().is_some() {
        return Err(PyBufferError::new_err(
            "NumPy currently does not support importing buffers which include suboffsets as they \
             are not compatible with the NumPy memory layout without a copy.  Consider copying the \
             original before trying to convert it to a NumPy array.",
        ));
    }
    let (format, itemsize) = match &scalar {
        Some((format, size)) => (format.as_str(), *size),
        None => (buf.format().to_str().unwrap_or("?"), buf.item_size()),
    };
    let dtype = match record {
        Some(d) => d,
        None => from_buffer_format(format, itemsize)
            .ok_or_else(|| unsupported(format!("buffer format '{format}'")))?,
    };
    let (shape, strides) = match scalar {
        Some(_) => (Vec::new(), Vec::new()),
        None => (buf.shape().to_vec(), buf.strides().to_vec()),
    };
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
    let iface = iface
        .cast_into::<PyDict>()
        .map_err(|_| PyValueError::new_err("Invalid __array_interface__ value, must be a dict"))?;
    if iface.get_item("typestr")?.is_none() {
        return Err(PyValueError::new_err("Missing __array_interface__ typestr"));
    }
    if iface.get_item("shape")?.is_none() {
        // NumPy then looks for another way to read the object, unless there is data.
        return match iface.get_item("data")? {
            Some(_) => Err(PyValueError::new_err("Missing __array_interface__ shape")),
            None => Ok(None),
        };
    }
    let get = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        iface
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("__array_interface__ has no '{key}'")))
    };
    let typestr: String = get("typestr")?.extract()?;
    let descr = match iface.get_item("descr")? {
        Some(d) if typestr.contains('V') => d.cast_into::<PyList>().ok(),
        _ => None,
    };
    let dtype = match obj.getattr("dtype") {
        // NumPy's own dtype says more than its `descr`.
        Ok(d) if typestr.contains('V') && d.getattr("names").is_ok_and(|n| !n.is_none()) => {
            crate::dtype::to_dtype(&d)?
        }
        _ => match descr {
            Some(descr) => crate::dtype::from_descr(&descr)?,
            None => DType::parse(&typestr).map_err(|_| unsupported(&typestr))?,
        },
    };
    let shape: Vec<usize> = sized(&get("shape")?)?;
    if shape.len() > 64 {
        return Err(PyValueError::new_err(
            "number of dimensions must be within [0, 64]",
        ));
    }
    let strides: Vec<isize> = match iface.get_item("strides")?.filter(|s| !s.is_none()) {
        Some(s) => sized(&s)?,
        None => numers::contiguous_strides(&shape, dtype.size(), Order::C)
            .map_err(|e| crate::error::to_py(obj.py(), e, "array"))?
            .to_vec(),
    };
    let data = iface.get_item("data")?.filter(|d| !d.is_none());
    if let Some(pair) = data.as_ref().filter(|d| d.is_instance_of::<PyTuple>()) {
        let (addr, readonly): (usize, bool) = pair.extract()?;
        // An address already points at element 0: `offset` is for buffers.
        let ptr = ptr::with_exposed_provenance_mut::<u8>(addr);
        let owner = Box::new(obj.clone().unbind());
        return on_memory(obj.py(), ptr, dtype, &shape, &strides, !readonly, owner).map(Some);
    }
    // A buffer, the object's own where there is no `data`: element 0 is `offset` bytes into it.
    let source = data.unwrap_or_else(|| obj.clone());
    let view = match PyMemoryView::from(&source) {
        // As NumPy: a `data` that says `None` and is no buffer is a type error, none at all is not.
        Err(_) if iface.get_item("data")?.is_none() => {
            return Err(PyValueError::new_err(
                "__array_interface__ has no 'data' and its object is no buffer",
            ));
        }
        view => view?,
    };
    let bytes = view.call_method1("cast", ("B",))?;
    let bytes = from_buffer(&bytes)?
        .ok_or_else(|| PyTypeError::new_err("__array_interface__ 'data' is not a buffer"))?;
    let offset: isize = match iface.get_item("offset")? {
        Some(o) => o.extract()?,
        None => 0,
    };
    if strides.len() != shape.len() || !within(bytes.len(), offset, dtype.size(), &shape, &strides)
    {
        return Err(PyValueError::new_err(
            "__array_interface__ describes more than its buffer holds",
        ));
    }
    let ptr = bytes.as_ptr().wrapping_offset(offset);
    let writeable = bytes.is_writeable();
    let owner = Box::new(bytes);
    on_memory(obj.py(), ptr, dtype, &shape, &strides, writeable, owner).map(Some)
}

/// Whether elements of `size` bytes, the first one `offset` bytes into a buffer of `len`, all
/// lie inside it.
fn within(len: usize, offset: isize, size: usize, shape: &[usize], strides: &[isize]) -> bool {
    if shape.contains(&0) {
        return true;
    }
    let ends = shape
        .iter()
        .zip(strides)
        .try_fold((0isize, 0isize), |(lo, hi), (&n, &s)| {
            let end = isize::try_from(n - 1).ok()?.checked_mul(s)?;
            Some(match end < 0 {
                true => (lo.checked_add(end)?, hi),
                false => (lo, hi.checked_add(end)?),
            })
        });
    ends.is_some_and(|(lo, hi)| {
        let first = offset.checked_add(lo);
        let past = offset
            .checked_add(hi)
            .and_then(|h| h.checked_add_unsigned(size));
        first.is_some_and(|f| f >= 0) && past.is_some_and(|p| p as usize <= len)
    })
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
    // A 16-byte float from outside is a long double or unknown, never numers' binary128.
    if dtype.holds_float128() {
        return Err(PyTypeError::new_err(
            "numers cannot read NumPy's long double: convert with astype('float64')",
        ));
    }
    if shape.contains(&0) || dtype.size() == 0 {
        return Array::zeros(dtype, shape, Order::C).map_err(err);
    }
    let (mut lo, mut hi) = (0isize, 0isize);
    for (&n, &s) in shape.iter().zip(strides) {
        let end = (n as isize - 1) * s;
        if end < 0 { lo += end } else { hi += end }
    }
    let len = (hi - lo) as usize + dtype.size();
    let start = NonNull::new(ptr.wrapping_offset(lo))
        .ok_or_else(|| PyValueError::new_err("data is NULL but array contains data"))?;
    // SAFETY: the exporter promises `len` initialized bytes from `start` (the lowest address
    // any element reaches), writable unless it said read-only, for as long as `owner` (its
    // buffer view, or the object itself) lives, which the storage guarantees.
    let storage = Arc::new(unsafe { Storage::foreign(start, len, owner) });
    let offset = (-lo) as usize;
    if (ptr as usize).is_multiple_of(dtype.align())
        && shape
            .iter()
            .zip(strides)
            .all(|(&n, s)| n == 1 || s % dtype.stride_unit() as isize == 0)
    {
        return Array::new(storage, offset, dtype, shape, strides, writeable).map_err(err);
    }
    // Unaligned items: see them as bytes and copy them to aligned memory. The copy is read-only:
    // a write to it would never reach the source.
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
    .try_copy(Order::C)
    .map_err(err)?;
    let strides = numers::contiguous_strides(shape, dtype.size(), Order::C).map_err(err)?;
    let storage = bytes.storage().clone();
    Array::new(storage, bytes.offset(), dtype, shape, &strides, false).map_err(err)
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

/// The file behind an open Python file object, as a handle of its own.
fn file_of(file: &Bound<'_, PyAny>) -> PyResult<std::fs::File> {
    let fd = file.call_method0("fileno")?;
    #[cfg(unix)]
    let owned = {
        // SAFETY: the Python file, alive for this call, keeps the descriptor open.
        let fd = unsafe { std::os::fd::BorrowedFd::borrow_raw(fd.extract()?) };
        fd.try_clone_to_owned()?
    };
    #[cfg(windows)]
    let owned = {
        // Python gives the C runtime's descriptor of the handle.
        let handle = file
            .py()
            .import("msvcrt")?
            .call_method1("get_osfhandle", (fd,))?;
        let handle: isize = handle.extract()?;
        // SAFETY: as above, for the handle.
        let handle = unsafe { std::os::windows::io::BorrowedHandle::borrow_raw(handle as _) };
        handle.try_clone_to_owned()?
    };
    Ok(owned.into())
}

/// An array on the bytes of an open Python file (`numpy.memmap`).
pub fn map_file(
    file: &Bound<'_, PyAny>,
    dtype: DType,
    mode: MapMode,
    offset: u64,
    shape: Option<&[usize]>,
    order: Order,
) -> PyResult<Array> {
    let handle = file_of(file)?;
    guard(file.py(), "memmap", || {
        // SAFETY: as in NumPy, a memmap is only good while no one shrinks its file.
        unsafe { numers::memmap::map_file(&handle, dtype, mode, offset, shape, order) }
    })
}

/// The array of an open `.npy` file, and the offset of its elements; of a file that is written
/// here if `new` describes one.
pub fn map_npy(
    file: &Bound<'_, PyAny>,
    mode: MapMode,
    new: Option<NewNpy>,
) -> PyResult<(Array, u64)> {
    let mut handle = file_of(file)?;
    guard(file.py(), "memmap", || {
        // SAFETY: as in `map_file`.
        unsafe {
            match new {
                Some(new) => numers::memmap::create_npy(&mut handle, &new),
                None => numers::memmap::map_npy(&mut handle, mode),
            }
        }
    })
}
