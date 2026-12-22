//! Allocations whose size the caller chooses: NumPy raises an exception where Rust's allocator
//! would abort the process or `Vec` panic.
#![forbid(unsafe_code)]

use std::hint::black_box;

use crate::error::{Error, Result};

/// Smaller allocations are not asked about first: they are not worth a trip to the allocator.
// ponytail: below this, memory that is truly gone still aborts; lower it if that is ever seen.
const ASK: usize = 1 << 26;

/// Fails as NumPy does if `count` values of `T` cannot be allocated now. Call it before code
/// that allocates them and cannot report a failure.
pub fn fits<T>(count: usize) -> Result<()> {
    check(count, size_of::<T>()).map(drop)
}

/// An empty `Vec` with room for `count` values, or [`Error::Memory`].
pub(crate) fn room<T>(count: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count)
        .map_err(|_| out_of_memory(count.saturating_mul(size_of::<T>())))?;
    Ok(v)
}

/// The number of elements of `shape`, after [`fits`] for that many values of `T`.
pub fn elements<T>(shape: &[usize]) -> Result<usize> {
    let n = crate::layout::checked_count(shape).ok_or_else(too_big)?;
    fits::<T>(n)?;
    Ok(n)
}

/// NumPy's "array is too big" rule: the bytes of the nonzero dimensions must be addressable, even
/// if another one is 0 or the strides repeat the same few bytes.
pub fn addressable(shape: &[usize], itemsize: usize) -> Result<()> {
    shape
        .iter()
        .filter(|&&n| n != 0)
        .try_fold(itemsize.max(1), |bytes, &n| bytes.checked_mul(n))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .map(drop)
        .ok_or_else(too_big)
}

/// The bytes of `count` items of `size` bytes, if they can be allocated now.
pub(crate) fn check(count: usize, size: usize) -> Result<usize> {
    let bytes = count
        .checked_mul(size)
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(too_big)?;
    if bytes >= ASK {
        let mut probe = Vec::<u8>::new();
        let got = probe.try_reserve_exact(bytes);
        // Without this the compiler may drop the unused allocation and take it to succeed.
        black_box(probe.as_ptr());
        got.map_err(|_| out_of_memory(bytes))?;
    }
    Ok(bytes)
}

pub(crate) fn too_big() -> Error {
    Error::value(
        "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size.",
    )
}

pub(crate) fn out_of_memory(bytes: usize) -> Error {
    Error::Memory(format!("Unable to allocate {}", size_text(bytes)))
}

/// `1.86 PiB`, three digits, as NumPy writes sizes.
pub(crate) fn size_text(bytes: usize) -> String {
    const UNITS: [&str; 6] = ["KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
    if bytes < 1024 {
        return format!("{bytes} bytes");
    }
    let (mut v, mut unit) = (bytes as f64 / 1024.0, 0);
    while v >= 999.5 && unit + 1 < UNITS.len() {
        v /= 1024.0;
        unit += 1;
    }
    let text = match v {
        _ if v >= 99.95 => format!("{v:.0}."),
        _ if v >= 9.995 => format!("{v:.1}"),
        _ => format!("{v:.2}"),
    };
    format!("{text} {}", UNITS[unit])
}
