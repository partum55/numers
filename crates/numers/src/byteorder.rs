//! Elements in the byte order that is not the machine's ([`DType::Swapped`]). Arrays keep them
//! as they are, so buffers and files round-trip; everything that reads the values converts them to
//! native order first, so results are native, as NumPy's are.
#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::sync::Mutex;

use crate::structured::{StructId, StructLayout};
use crate::{Array, DType, Result};

/// `d` for as long as the program runs: one copy of each dtype that was ever swapped.
fn interned(d: DType) -> &'static DType {
    static SEEN: Mutex<Option<HashSet<&'static DType>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_default();
    if let Some(&d) = seen.get(&d) {
        return d;
    }
    let d: &'static DType = Box::leak(Box::new(d));
    seen.insert(d);
    d
}

/// The record with the dtype of every field changed by `f`, in the same places.
fn with_fields(s: StructId, f: fn(DType) -> DType) -> DType {
    let layout = s.layout();
    let mut fields = layout.fields().to_vec();
    for field in &mut fields {
        field.dtype = f(field.dtype);
    }
    StructLayout::placed(fields, Some(layout.size()), layout.is_aligned())
        .expect("another byte order moves no field")
}

impl DType {
    /// This dtype in the other byte order (`numpy.dtype.newbyteorder()`): every field of a record,
    /// and nothing for elements made of single bytes.
    ///
    /// ```
    /// use numers::DType;
    ///
    /// let other = DType::F64.swapped();
    /// assert!(!other.is_native() && DType::U8.swapped().is_native());
    /// assert_eq!(other.swapped(), DType::F64);
    /// ```
    pub fn swapped(self) -> DType {
        match self {
            DType::Swapped(d) => *d,
            DType::Struct(s) => with_fields(s, DType::swapped),
            DType::Bytes(_) | DType::Opaque { .. } | DType::VString(_) => self,
            d if d.size() == 1 => d,
            d => DType::Swapped(interned(d)),
        }
    }

    /// Whether the elements, every field of a record included, are in the machine's byte order.
    pub fn is_native(self) -> bool {
        match self {
            DType::Swapped(_) => false,
            DType::Struct(s) => s.layout().fields().iter().all(|f| f.dtype.is_native()),
            _ => true,
        }
    }

    /// This dtype in the machine's byte order.
    pub fn native(self) -> DType {
        match self {
            DType::Swapped(d) => *d,
            DType::Struct(s) if !self.is_native() => with_fields(s, DType::native),
            d => d,
        }
    }
}

/// Reverses, in each element of `bytes`, the numbers that `dtype` holds in the other byte order:
/// the two parts of a complex number and the code points of a string one by one.
pub fn swap_bytes(dtype: DType, bytes: &mut [u8]) {
    if dtype.is_native() || dtype.size() == 0 {
        return;
    }
    for element in bytes.chunks_exact_mut(dtype.size()) {
        match dtype {
            DType::Swapped(&d) => {
                let part = match d {
                    DType::C64 | DType::Str(_) => 4,
                    DType::C128 => 8,
                    d => d.size(),
                };
                element.chunks_exact_mut(part).for_each(<[u8]>::reverse);
            }
            DType::Struct(s) => {
                for f in s.layout().fields() {
                    swap_bytes(f.dtype, &mut element[f.offset..f.offset + f.size()]);
                }
            }
            _ => {}
        }
    }
}

/// A copy of `a` with the bytes reversed where `foreign` is not native, seen as `into`.
fn reordered(a: &Array, foreign: DType, into: DType) -> Result<Array> {
    if foreign.fields().is_some() {
        let mut bytes = a.element_bytes().concat();
        swap_bytes(foreign, &mut bytes);
        return Array::from_bytes(into, a.shape(), &bytes);
    }
    let out = crate::manip::byteswap(a)?;
    out.view_with_dtype(into, 0, out.shape(), out.strides())
}

impl Array {
    /// The array with its elements in the machine's byte order: itself (the same memory) if they
    /// are, else a converted copy.
    ///
    /// ```
    /// use numers::{Array, DType};
    ///
    /// let big = Array::from_bytes(DType::parse(">i2")?, &[2], &[0, 1, 0, 2])?;
    /// assert_eq!(big.to_native()?.to_vec::<i16>(), Some(vec![1, 2]));
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn to_native(&self) -> Result<Array> {
        if self.dtype().is_native() {
            return Ok(self.clone());
        }
        reordered(self, self.dtype(), self.dtype().native())
    }

    /// The native array `self` with its elements in the byte order of `like`, a dtype of the same
    /// kind.
    pub(crate) fn in_order_of(self, like: DType) -> Result<Array> {
        if like.is_native() {
            return Ok(self);
        }
        // The width or unit may have come from the data; the fields of a record are `like`'s.
        let into = match like.fields() {
            Some(_) => like,
            None => self.dtype().swapped(),
        };
        reordered(&self, into, into)
    }
}
