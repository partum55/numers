//! Strided copies, repeats, rolls and tiles of raw buffers and arrays.

use crate::kernels::walk::{self};
use crate::{Error, MAX_NDIM, Result};

/// Copies elements of `src` (with element `strides`) into contiguous C-order buffer `dst`.
///
/// # Safety
/// `src` must be valid for `shape` and `strides`; `dst` must hold `shape.iter().product() * elem_size` bytes.
pub unsafe fn copy_strided_c(
    shape: &[usize],
    src: *const u8,
    strides: &[isize],
    mut dst: *mut u8,
    elem_size: usize,
) {
    if shape.contains(&0) {
        return;
    }
    if shape.is_empty() {
        unsafe { dst.copy_from_nonoverlapping(src, elem_size) };
        return;
    }
    let last = shape[shape.len() - 1];
    let step = strides[shape.len() - 1] * elem_size as isize;
    walk::lines(shape, [strides], |_, [off]| unsafe {
        let row = src.offset(off * elem_size as isize);
        if step == elem_size as isize {
            let bytes = last * elem_size;
            dst.copy_from_nonoverlapping(row, bytes);
            dst = dst.add(bytes);
        } else {
            for i in 0..last as isize {
                dst.copy_from_nonoverlapping(row.offset(i * step), elem_size);
                dst = dst.add(elem_size);
            }
        }
    });
}

/// Copies elements of `src` into contiguous Fortran-order buffer `dst`.
///
/// # Safety
/// As for [`copy_strided_c`].
pub unsafe fn copy_strided_f(
    shape: &[usize],
    src: *const u8,
    strides: &[isize],
    dst: *mut u8,
    elem_size: usize,
) {
    if shape.contains(&0) {
        return;
    }
    let ndim = shape.len();
    let mut rev_shape = shape.to_vec();
    rev_shape.reverse();
    let mut rev_strides = strides[..ndim].to_vec();
    rev_strides.reverse();
    unsafe { copy_strided_c(&rev_shape, src, &rev_strides, dst, elem_size) };
}

/// Copies `src` (`shape`) into `dst` (`shape`) with arbitrary byte-element strides.
///
/// # Safety
/// `src` and `dst` must be valid for `shape` with element strides and not overlap.
pub unsafe fn copy_strided_to(
    shape: &[usize],
    src: (*const u8, &[isize]),
    dst: (*mut u8, &[isize]),
    elem_size: usize,
) {
    if shape.contains(&0) {
        return;
    }
    if shape.is_empty() {
        unsafe { dst.0.copy_from_nonoverlapping(src.0, elem_size) };
        return;
    }
    let es = elem_size as isize;
    walk::walk(shape, [dst.1, src.1], |at, len, step| unsafe {
        let (d0, s0) = (dst.0.offset(at[0] * es), src.0.offset(at[1] * es));
        if step == [1, 1] {
            d0.copy_from_nonoverlapping(s0, len * elem_size);
        } else {
            let (sd, ss) = (step[0] * es, step[1] * es);
            for i in 0..len as isize {
                d0.offset(i * sd)
                    .copy_from_nonoverlapping(s0.offset(i * ss), elem_size);
            }
        }
    });
}

/// Repeats elements along `axis` according to `repeats` (length 1 or `shape[axis]`).
///
/// # Safety
/// `src` must be valid for `shape` and `dst` for `shape` with `axis` scaled by sum of `repeats`.
pub unsafe fn repeat_raw(
    shape: &[usize],
    axis: usize,
    repeats: &[usize],
    src: (*const u8, &[isize]),
    dst: (*mut u8, &[isize]),
    elem_size: usize,
) {
    let n = shape[axis];
    if n == 0 || shape.contains(&0) {
        return;
    }
    let es = elem_size as isize;
    let (sa, sd) = (src.1[axis] * es, dst.1[axis] * es);
    let mut outer = [1usize; MAX_NDIM];
    outer[..shape.len()].copy_from_slice(shape);
    outer[axis] = 1;
    walk::walk(
        &outer[..shape.len()],
        [dst.1, src.1],
        |at, len, step| unsafe {
            for i in 0..len as isize {
                let sp = src.0.offset((at[1] + i * step[1]) * es);
                let dp = dst.0.offset((at[0] + i * step[0]) * es);
                let mut out_j = 0isize;
                for j in 0..n {
                    let r = if repeats.len() == 1 {
                        repeats[0]
                    } else {
                        repeats[j]
                    };
                    let src_elem = sp.offset(j as isize * sa);
                    for _ in 0..r {
                        dp.offset(out_j * sd)
                            .copy_from_nonoverlapping(src_elem, elem_size);
                        out_j += 1;
                    }
                }
            }
        },
    );
}

/// Tiles `src` (`src_shape`) into `dst` (`dst_shape`).
///
/// # Safety
/// `src` and `dst` must be valid for `src_shape` and `dst_shape`.
pub unsafe fn tile_raw(
    src_shape: &[usize],
    src: (*const u8, &[isize]),
    dst_shape: &[usize],
    dst: (*mut u8, &[isize]),
    elem_size: usize,
) {
    if dst_shape.contains(&0) {
        return;
    }
    let ndim = dst_shape.len();
    let lead = ndim - src_shape.len();
    let mut pad_shape = [1usize; MAX_NDIM];
    let mut pad_strides = [0isize; MAX_NDIM];
    pad_shape[lead..ndim].copy_from_slice(src_shape);
    pad_strides[lead..ndim].copy_from_slice(src.1);
    let es = elem_size as isize;
    let last = dst_shape[ndim - 1];
    let last_src = pad_shape[ndim - 1];
    let sd_last = dst.1[ndim - 1] * es;
    let ss_last = pad_strides[ndim - 1] * es;
    walk::lines(dst_shape, [dst.1], |idx, [od]| unsafe {
        let mut os = 0isize;
        for ax in 0..ndim - 1 {
            os += (idx[ax] % pad_shape[ax]) as isize * pad_strides[ax];
        }
        let sp = src.0.offset(os * es);
        let dp = dst.0.offset(od * es);
        for c in 0..last {
            dp.offset(c as isize * sd_last)
                .copy_from_nonoverlapping(sp.offset((c % last_src) as isize * ss_last), elem_size);
        }
    });
}

/// Safe wrapper copying `src` into `dst` (matching dtype and shape, guarding overlap).
pub(crate) fn copy_into(src: &crate::Array, dst: &crate::Array) -> Result<()> {
    if src.dtype() != dst.dtype() {
        return Err(Error::IncompatibleDType {
            expected: dst.dtype(),
            got: src.dtype(),
        });
    }
    if src.shape() != dst.shape() {
        return Err(Error::ShapeMismatch);
    }
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if dst.has_internal_overlap() {
        return Err(Error::InvalidValue);
    }
    if dst.is_empty() || dst.same_layout(src) {
        return Ok(());
    }
    let owned;
    let safe_src = if dst.may_overlap(src) {
        owned = src.copy(crate::Order::C);
        &owned
    } else {
        src
    };
    let sa = safe_src.element_strides();
    let sd = dst.element_strides();
    // SAFETY: shapes, dtypes, writeability, non-overlap, and bounds are all verified above.
    unsafe {
        copy_strided_to(
            dst.shape(),
            (safe_src.as_ptr().cast_const(), &sa),
            (dst.as_ptr(), &sd),
            dst.itemsize(),
        );
    }
    Ok(())
}

/// Safe wrapper shifting `src` along multiple axes by `shifts` into `dst`.
pub(crate) fn roll_into(src: &crate::Array, dst: &crate::Array, shifts: &[isize]) -> Result<()> {
    if src.dtype() != dst.dtype() {
        return Err(Error::IncompatibleDType {
            expected: dst.dtype(),
            got: src.dtype(),
        });
    }
    if src.shape() != dst.shape() || shifts.len() != src.ndim() {
        return Err(Error::ShapeMismatch);
    }
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if dst.has_internal_overlap() {
        return Err(Error::InvalidValue);
    }
    if dst.is_empty() {
        return Ok(());
    }
    let owned;
    let safe_src = if dst.may_overlap(src) {
        owned = src.copy(crate::Order::C);
        &owned
    } else {
        src
    };
    let sa = safe_src.element_strides();
    let sd = dst.element_strides();
    let shape = dst.shape();
    let es = dst.itemsize();
    if shape.is_empty() {
        // SAFETY: 0-D non-overlapping valid element.
        unsafe { dst.as_ptr().copy_from_nonoverlapping(safe_src.as_ptr(), es) };
        return Ok(());
    }
    let ndim = shape.len();
    let mut src_off = [0usize; MAX_NDIM];
    for (ax, (&n, &sh)) in shape.iter().zip(shifts).enumerate() {
        src_off[ax] = (-sh).rem_euclid(n as isize) as usize;
    }
    let es_i = es as isize;
    let last = shape[ndim - 1];
    let last_off = src_off[ndim - 1];
    let last_rem = last - last_off;
    let sd_last = sd[ndim - 1] * es_i;
    let ss_last = sa[ndim - 1] * es_i;
    let sp_base = safe_src.as_ptr().cast_const();
    let dp_base = dst.as_ptr();
    walk::lines(shape, [&sd], |idx, [od]| {
        let mut os = 0isize;
        for ax in 0..ndim - 1 {
            let rem = shape[ax] - src_off[ax];
            let c = if idx[ax] < rem {
                idx[ax] + src_off[ax]
            } else {
                idx[ax] - rem
            };
            os += c as isize * sa[ax];
        }
        // SAFETY: `safe_src` and `dst` are valid, non-overlapping, and indices stay in `0..shape[ax]`.
        unsafe {
            let sp = sp_base.offset(os * es_i);
            let dp = dp_base.offset(od * es_i);
            for c in 0..last {
                let sc = if c < last_rem {
                    c + last_off
                } else {
                    c - last_rem
                };
                dp.offset(c as isize * sd_last)
                    .copy_from_nonoverlapping(sp.offset(sc as isize * ss_last), es);
            }
        }
    });
    Ok(())
}

/// Safe wrapper repeating `src` along `axis` according to `repeats` into `dst`.
pub(crate) fn repeat_into(
    src: &crate::Array,
    dst: &crate::Array,
    axis: usize,
    repeats: &[usize],
) -> Result<()> {
    if src.dtype() != dst.dtype() {
        return Err(Error::IncompatibleDType {
            expected: dst.dtype(),
            got: src.dtype(),
        });
    }
    if axis >= src.ndim() || src.ndim() != dst.ndim() {
        return Err(Error::ShapeMismatch);
    }
    if repeats.len() != 1 && repeats.len() != src.shape()[axis] {
        return Err(Error::ShapeMismatch);
    }
    let expected_len: usize = if repeats.len() == 1 {
        src.shape()[axis]
            .checked_mul(repeats[0])
            .ok_or(Error::InvalidValue)?
    } else {
        repeats.iter().sum()
    };
    for (i, (&s, &d)) in src.shape().iter().zip(dst.shape()).enumerate() {
        if (i == axis && d != expected_len) || (i != axis && d != s) {
            return Err(Error::ShapeMismatch);
        }
    }
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if dst.has_internal_overlap() {
        return Err(Error::InvalidValue);
    }
    if dst.is_empty() {
        return Ok(());
    }
    let owned;
    let safe_src = if dst.may_overlap(src) {
        owned = src.copy(crate::Order::C);
        &owned
    } else {
        src
    };
    let sa = safe_src.element_strides();
    let sd = dst.element_strides();
    // SAFETY: shapes, axis, repeats, writeability, and non-overlap verified above.
    unsafe {
        repeat_raw(
            safe_src.shape(),
            axis,
            repeats,
            (safe_src.as_ptr().cast_const(), &sa),
            (dst.as_ptr(), &sd),
            dst.itemsize(),
        );
    }
    Ok(())
}

/// Safe wrapper tiling `src` into `dst`.
pub(crate) fn tile_into(src: &crate::Array, dst: &crate::Array) -> Result<()> {
    if src.dtype() != dst.dtype() {
        return Err(Error::IncompatibleDType {
            expected: dst.dtype(),
            got: src.dtype(),
        });
    }
    if dst.ndim() < src.ndim() {
        return Err(Error::ShapeMismatch);
    }
    let lead = dst.ndim() - src.ndim();
    for (i, &s) in src.shape().iter().enumerate() {
        let d = dst.shape()[lead + i];
        if (s == 0 && d != 0) || (s > 0 && !d.is_multiple_of(s)) {
            return Err(Error::ShapeMismatch);
        }
    }
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if dst.has_internal_overlap() {
        return Err(Error::InvalidValue);
    }
    if dst.is_empty() {
        return Ok(());
    }
    let owned;
    let safe_src = if dst.may_overlap(src) {
        owned = src.copy(crate::Order::C);
        &owned
    } else {
        src
    };
    let sa = safe_src.element_strides();
    let sd = dst.element_strides();
    // SAFETY: shapes, writeability, and non-overlap verified above.
    unsafe {
        tile_raw(
            safe_src.shape(),
            (safe_src.as_ptr().cast_const(), &sa),
            dst.shape(),
            (dst.as_ptr(), &sd),
            dst.itemsize(),
        );
    }
    Ok(())
}
