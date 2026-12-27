//! How the Python package numers and extension modules built with numers-pyo3 hand each other
//! arrays. Each has its own copy of this crate, of its own version, so nothing here may depend on
//! how Rust lays out an [`Array`]: all that crosses is `repr(C)` and described by [`VERSION`].

use std::ffi::{c_int, c_void};
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::{Array, DType, ErrAction, ErrState, Result, Storage};

/// The version of [`Api`] and [`Shared`]. Any change to them, or to the order of [`DTYPES`], needs
/// a new one: a module that finds another version uses the buffer protocol.
pub const VERSION: u32 = 1;

/// The most axes of an array that is handed over like this.
pub const MAX_AXES: usize = 8;

/// The dtypes by the number that stands for them in [`Shared`].
const DTYPES: [DType; 14] = [
    DType::F64,
    DType::I64,
    DType::C128,
    DType::F32,
    DType::Bool,
    DType::I32,
    DType::C64,
    DType::U8,
    DType::I8,
    DType::U16,
    DType::I16,
    DType::U32,
    DType::U64,
    DType::F16,
];

/// An array for another copy of this crate: where its elements are, and what keeps them there.
#[repr(C)]
pub struct Shared {
    /// The lowest address that an element is at, and the bytes from there to the end of the last.
    start: NonNull<u8>,
    len: usize,
    /// Of the first element, from `start`.
    offset: usize,
    dtype: u32,
    writeable: u32,
    ndim: usize,
    shape: [usize; MAX_AXES],
    strides: [isize; MAX_AXES],
    /// A boxed [`Array`] of the library that made this, which `release` drops.
    owner: *mut c_void,
    release: unsafe extern "C" fn(*mut c_void),
}

// SAFETY: `owner` is an `Array`, which is `Send` and `Sync`, and is only touched to drop it.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: `release` came with `owner`, and this is the only call.
        unsafe { (self.release)(self.owner) }
    }
}

unsafe extern "C" fn release(owner: *mut c_void) {
    // SAFETY: `Shared::new` made this box, and calls this once.
    drop(unsafe { Box::from_raw(owner.cast::<Array>()) });
}

unsafe extern "C" fn release_export(owner: *mut c_void) {
    // SAFETY: as in `release`.
    let array = unsafe { Box::from_raw(owner.cast::<Array>()) };
    array.storage().release();
}

impl Shared {
    /// `a` for the other side; `None` if only the buffer protocol can pass it: without elements,
    /// with many axes, or of a dtype that is no number. With `export`, its storage counts an export
    /// for as long as the other side has it.
    pub fn new(a: &Array, export: bool) -> Option<Self> {
        let dtype = DTYPES.iter().position(|&d| d == a.dtype())?;
        if a.ndim() > MAX_AXES || a.is_empty() {
            return None;
        }
        let (mut shape, mut strides) = ([0; MAX_AXES], [0; MAX_AXES]);
        shape[..a.ndim()].copy_from_slice(a.shape());
        strides[..a.ndim()].copy_from_slice(a.strides());
        let (mut low, mut high) = (0isize, 0isize);
        for (&n, &s) in a.shape().iter().zip(a.strides()) {
            let end = (n as isize - 1) * s;
            if end < 0 { low += end } else { high += end }
        }
        let start = NonNull::new(a.as_ptr().wrapping_offset(low))?;
        if export {
            a.storage().retain_export();
        }
        Some(Shared {
            start,
            len: (high - low) as usize + a.itemsize(),
            offset: low.unsigned_abs(),
            dtype: dtype as u32,
            writeable: a.is_writeable().into(),
            ndim: a.ndim(),
            shape,
            strides,
            owner: Box::into_raw(Box::new(a.clone())).cast(),
            release: if export { release_export } else { release },
        })
    }

    /// The array on the same memory, which is read-only unless `writeable`, and if it was so before.
    ///
    /// # Safety
    /// The result does not know of the array that `self` was made from. With `writeable`, nothing
    /// else may use that memory while the result is written, as for [`Array::writer_shared`].
    pub unsafe fn into_array(self, writeable: bool) -> Result<Array> {
        let (start, len, offset, ndim) = (self.start, self.len, self.offset, self.ndim);
        let (shape, strides) = (self.shape, self.strides);
        let dtype = DTYPES[self.dtype as usize];
        let writeable = writeable && self.writeable != 0;
        // SAFETY: `Shared::new` took these bytes from an array that `self` keeps alive, whose
        // elements are all initialized numbers.
        let storage = Arc::new(unsafe { Storage::foreign(start, len, Box::new(self)) });
        Array::new(
            storage,
            offset,
            dtype,
            &shape[..ndim],
            &strides[..ndim],
            writeable,
        )
    }
}

/// What the capsule [`CAPSULE`] of the Python package points at. The `*mut c_void` are
/// `PyObject*`, and both functions need the GIL.
#[repr(C)]
pub struct Api {
    /// [`VERSION`]: the one field that every version starts with.
    pub version: u32,
    /// The type `numers.Array`.
    pub array_type: *const c_void,
    /// Writes the array of an object whose type is exactly `array_type`, and returns 1; or 0, if it
    /// has to go through the buffer protocol.
    pub get: unsafe extern "C" fn(*mut c_void, *mut Shared) -> c_int,
    /// A new `numers.Array` on what it takes over, or null with a Python exception set.
    pub make: unsafe extern "C" fn(*mut Shared) -> *mut c_void,
}

// SAFETY: a table that nothing changes.
unsafe impl Send for Api {}
// SAFETY: as above.
unsafe impl Sync for Api {}

/// The name of the capsule, which is the attribute it is kept as.
pub const CAPSULE: &std::ffi::CStr = c"numers._numers._C_API";

/// What the capsule [`ERRSTATE`] points at: a table of its own, so that modules which know only
/// [`Api`] still find that one unchanged.
#[repr(C)]
pub struct ErrApi {
    /// [`VERSION`], as in [`Api`].
    pub version: u32,
    /// The error state of the running context for [`unpack`], or [`FAILED`] with a Python exception
    /// set. Needs the GIL.
    pub state: unsafe extern "C" fn() -> u32,
}

/// The name of the capsule of [`ErrApi`].
pub const ERRSTATE: &std::ffi::CStr = c"numers._numers._ERRSTATE";

/// No error state: every action has a number below 15.
pub const FAILED: u32 = u32::MAX;

/// The actions by the number that stands for them, four bits each. As with [`DTYPES`], another order
/// needs another version.
const ACTIONS: [ErrAction; 6] = [
    ErrAction::Ignore,
    ErrAction::Warn,
    ErrAction::Raise,
    ErrAction::Print,
    ErrAction::Call,
    ErrAction::Log,
];

/// `s` as one number.
pub fn pack(s: ErrState) -> u32 {
    let number = |a| ACTIONS.iter().position(|&b| a == b).expect("all actions") as u32;
    number(s.divide) | number(s.over) << 4 | number(s.under) << 8 | number(s.invalid) << 12
}

/// The error state that [`pack`] made `bits` of; `None` for any other number.
pub fn unpack(bits: u32) -> Option<ErrState> {
    let action = |i: u32| ACTIONS.get((bits >> (4 * i) & 15) as usize).copied();
    (bits >> 16 == 0).then_some(())?;
    Some(ErrState {
        divide: action(0)?,
        over: action(1)?,
        under: action(2)?,
        invalid: action(3)?,
    })
}

/// Gives `shared` to `make`, which takes it over.
///
/// # Safety
/// As for a call of [`Api::make`].
pub unsafe fn make(api: &Api, shared: Shared) -> *mut c_void {
    // SAFETY: `make` reads `shared` once, and from then on it is dropped there and not here.
    unsafe { (api.make)(&raw mut *ManuallyDrop::new(shared)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Order;

    fn numbers(dtype: DType) -> Array {
        let a = Array::from_vec((0..12i64).collect(), &[3, 4]).unwrap();
        a.astype(dtype).unwrap()
    }

    #[test]
    fn arrays_arrive_as_they_were() {
        for dtype in DTYPES {
            let a = numbers(dtype);
            let views = [
                a.clone(),
                a.t(),
                a.view(
                    a.itemsize() as isize * 11,
                    &[3, 2],
                    &[-(a.itemsize() as isize) * 4, -(a.itemsize() as isize) * 2],
                )
                .unwrap(),
                a.view(0, &[], &[]).unwrap(),
            ];
            for v in views {
                let there = Shared::new(&v, false).unwrap();
                // SAFETY: nothing is written.
                let there = unsafe { there.into_array(true) }.unwrap();
                assert_eq!(there.as_ptr(), v.as_ptr());
                assert_eq!((there.dtype(), there.shape()), (dtype, v.shape()));
                assert_eq!(there.strides(), v.strides());
                assert_eq!(there.is_writeable(), v.is_writeable());
                assert_eq!(
                    there.copy(Order::C).element_bytes(),
                    v.copy(Order::C).element_bytes()
                );
            }
        }
    }

    #[test]
    fn the_memory_lives_as_long_as_the_array() {
        let a = numbers(DType::F64);
        let storage = Arc::downgrade(a.storage());
        let there = Shared::new(&a, false).unwrap();
        // SAFETY: nothing is written.
        let there = unsafe { there.into_array(true) }.unwrap();
        drop(a);
        assert_eq!(there.to_vec::<f64>().unwrap()[11], 11.0);
        assert!(storage.upgrade().is_some());
        drop(there);
        assert!(storage.upgrade().is_none());
    }

    #[test]
    fn an_export_counts_until_it_ends() {
        let a = numbers(DType::I32);
        let there = Shared::new(&a, true).unwrap();
        assert_eq!(a.storage().exports(), 1);
        // SAFETY: nothing is written.
        let there = unsafe { there.into_array(false) }.unwrap();
        assert!(!there.is_writeable());
        assert_eq!(a.storage().exports(), 1);
        drop(there);
        assert_eq!(a.storage().exports(), 0);
        drop(Shared::new(&a, true).unwrap());
        assert_eq!(a.storage().exports(), 0);
    }

    #[test]
    fn error_states_arrive_as_they_were() {
        for (i, &a) in ACTIONS.iter().enumerate() {
            let state = ErrState {
                divide: a,
                over: ACTIONS[(i + 1) % 6],
                under: ACTIONS[(i + 2) % 6],
                invalid: ACTIONS[(i + 3) % 6],
            };
            assert_eq!(unpack(pack(state)), Some(state));
        }
        assert_eq!(unpack(FAILED), None);
        assert_eq!(unpack(6), None);
    }

    #[test]
    fn what_the_buffer_protocol_has_to_pass() {
        let empty = Array::zeros(DType::F64, &[0, 3], Order::C).unwrap();
        let deep = Array::zeros(DType::F64, &[1; MAX_AXES + 1], Order::C).unwrap();
        let text = Array::zeros(DType::Str(3), &[2], Order::C).unwrap();
        for a in [empty, deep, text] {
            assert!(Shared::new(&a, true).is_none());
            assert_eq!(a.storage().exports(), 0);
        }
    }
}
