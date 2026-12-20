//! Strided copies, repeats, rolls and tiles of raw buffers and arrays.

use crate::kernels::walk::{self};
use crate::{Error, MAX_NDIM, Result};

/// Copies elements of `src` (with byte `strides`, as everywhere in this module) into contiguous C-order buffer `dst`.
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
    let step = strides[shape.len() - 1];
    if let Some(near) = nearest_axis(shape, strides) {
        let copy = match elem_size {
            1 => copy_tiles::<1>,
            2 => copy_tiles::<2>,
            4 => copy_tiles::<4>,
            8 => copy_tiles::<8>,
            16 => copy_tiles::<16>,
            _ => copy_tiles::<0>,
        };
        return unsafe { copy(shape, src, strides, dst, elem_size, near) };
    }
    walk::lines(shape, [strides], |_, [off]| unsafe {
        let row = src.offset(off);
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

/// Rows and columns of the tiles of [`copy_tiles`].
const TILE: usize = 32;

/// The axis along which the elements of `src` are closest, if that is not the last one and the
/// array is large enough for [`copy_tiles`]: transposed arrays, mostly.
fn nearest_axis(shape: &[usize], strides: &[isize]) -> Option<usize> {
    let last = shape.len() - 1;
    let near = (0..last)
        .filter(|&i| shape[i] > 1)
        .min_by_key(|&i| strides[i].unsigned_abs())?;
    let closer = strides[near].unsigned_abs() < strides[last].unsigned_abs();
    (closer && shape[near] >= TILE && shape[last] >= TILE).then_some(near)
}

/// [`copy_strided_c`] in square tiles over axis `near` and the last one, so that each cache line
/// of either side is used up before it is dropped, and on threads. `N` is as in `copy_elem`.
///
/// # Safety
/// As for [`copy_strided_c`]; `shape` has no zeros, and `near` is not its last axis.
unsafe fn copy_tiles<const N: usize>(
    shape: &[usize],
    src: *const u8,
    strides: &[isize],
    dst: *mut u8,
    elem_size: usize,
    near: usize,
) {
    let last = shape.len() - 1;
    let mut out = vec![elem_size as isize; shape.len()];
    for i in (0..last).rev() {
        out[i] = out[i + 1] * shape[i + 1] as isize;
    }
    let outer: usize = (0..last).filter(|&i| i != near).map(|i| shape[i]).product();
    // One unit of work: the tiles in `TILE` steps along `near`, at one place of the outer axes.
    let bands = shape[near].div_ceil(TILE);
    let grain = (1usize << 16).div_ceil(TILE * shape[last]);
    let run = |from: usize, to: usize| {
        for unit in from..to {
            let (mut at, band) = (unit / bands, unit % bands);
            let (mut s, mut d) = (0isize, 0isize);
            for i in (0..last).rev().filter(|&i| i != near) {
                let k = (at % shape[i]) as isize;
                at /= shape[i];
                s += k * strides[i];
                d += k * out[i];
            }
            let rows = band * TILE..shape[near].min((band + 1) * TILE);
            for left in (0..shape[last]).step_by(TILE) {
                for row in rows.clone() {
                    let s = s + row as isize * strides[near];
                    let d = d + row as isize * out[near];
                    for col in left..shape[last].min(left + TILE) {
                        let col = col as isize;
                        // SAFETY: every axis is indexed within `shape`, for which the caller
                        // vouches on both sides.
                        unsafe {
                            super::gather::copy_elem::<N>(
                                src.offset(s + col * strides[last]),
                                dst.offset(d + col * elem_size as isize),
                                elem_size,
                            );
                        }
                    }
                }
            }
        }
    };
    // SAFETY: each unit writes elements of `dst` of its own.
    unsafe { super::par::pieces(outer * bands, grain, run) };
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

/// Copies `src` (`shape`) into `dst` (`shape`) with arbitrary byte strides.
///
/// # Safety
/// `src` and `dst` must be valid for `shape` with their strides and not overlap.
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
        let (d0, s0) = (dst.0.offset(at[0]), src.0.offset(at[1]));
        if step == [es, es] {
            d0.copy_from_nonoverlapping(s0, len * elem_size);
        } else {
            let [sd, ss] = step;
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
    let (sa, sd) = (src.1[axis], dst.1[axis]);
    let mut outer = [1usize; MAX_NDIM];
    outer[..shape.len()].copy_from_slice(shape);
    outer[axis] = 1;
    walk::walk(
        &outer[..shape.len()],
        [dst.1, src.1],
        |at, len, step| unsafe {
            for i in 0..len as isize {
                let sp = src.0.offset(at[1] + i * step[1]);
                let dp = dst.0.offset(at[0] + i * step[0]);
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
    let last = dst_shape[ndim - 1];
    let last_src = pad_shape[ndim - 1];
    let sd_last = dst.1[ndim - 1];
    let ss_last = pad_strides[ndim - 1];
    walk::lines(dst_shape, [dst.1], |idx, [od]| unsafe {
        let mut os = 0isize;
        for ax in 0..ndim - 1 {
            os += (idx[ax] % pad_shape[ax]) as isize * pad_strides[ax];
        }
        let sp = src.0.offset(os);
        let dp = dst.0.offset(od);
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
    if let Some(done) = crate::structured::copy_fields(src, dst) {
        return done;
    }
    let owned;
    let safe_src = if dst.may_overlap(src) {
        owned = src.copy(crate::Order::C);
        &owned
    } else {
        src
    };
    let (sa, sd) = (safe_src.strides(), dst.strides());
    // SAFETY: shapes, dtypes, writeability, non-overlap, and bounds are all verified above.
    unsafe {
        copy_strided_to(
            dst.shape(),
            (safe_src.as_ptr().cast_const(), sa),
            (dst.as_ptr(), sd),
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
    let (sa, sd) = (safe_src.strides(), dst.strides());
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
    let last = shape[ndim - 1];
    let last_off = src_off[ndim - 1];
    let last_rem = last - last_off;
    let sd_last = sd[ndim - 1];
    let ss_last = sa[ndim - 1];
    let sp_base = safe_src.as_ptr().cast_const();
    let dp_base = dst.as_ptr();
    walk::lines(shape, [sd], |idx, [od]| {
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
            let sp = sp_base.offset(os);
            let dp = dp_base.offset(od);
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
    let (sa, sd) = (safe_src.strides(), dst.strides());
    // SAFETY: shapes, axis, repeats, writeability, and non-overlap verified above.
    unsafe {
        repeat_raw(
            safe_src.shape(),
            axis,
            repeats,
            (safe_src.as_ptr().cast_const(), sa),
            (dst.as_ptr(), sd),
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
    let (sa, sd) = (safe_src.strides(), dst.strides());
    // SAFETY: shapes, writeability, and non-overlap verified above.
    unsafe {
        tile_raw(
            safe_src.shape(),
            (safe_src.as_ptr().cast_const(), sa),
            dst.shape(),
            (dst.as_ptr(), sd),
            dst.itemsize(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{Array, Order};

    /// Copies in tiles give what indexing gives: any order of the axes, reversed ones and
    /// elements of every size.
    #[test]
    fn transposed_copies() {
        let shapes = [[33, 1, 40], [2, 35, 64], [40, 3, 32], [70, 33, 1]];
        let dtypes = ["V3", "i1", "f2", "i4", "i8", "c16"];
        // Miri is slow, and looks for bad memory accesses only.
        let few = cfg!(miri);
        for shape in &shapes[..if few { 1 } else { 4 }] {
            let n: usize = shape.iter().product();
            let ints = Array::from_vec((0..n as i64).collect::<Vec<_>>(), shape).unwrap();
            for &dtype in &dtypes[..if few { 2 } else { 6 }] {
                let a = match dtype {
                    "V3" => {
                        let bytes: Vec<u8> = (0..3 * n).map(|i| (i % 251) as u8).collect();
                        Array::from_bytes(crate::DType::parse("V3").unwrap(), shape, &bytes)
                    }
                    d => ints.astype(crate::DType::parse(d).unwrap()),
                }
                .unwrap();
                for axes in [[2, 1, 0], [0, 2, 1], [1, 2, 0], [2, 0, 1]] {
                    let t = a.permute(&axes).unwrap();
                    let flipped = t.flip(Some(&[0, 2])).unwrap();
                    for x in [t, flipped] {
                        for order in [Order::C, Order::F] {
                            let y = x.copy(order);
                            assert_eq!(y.shape(), x.shape());
                            assert!(y.element_bytes() == x.element_bytes(), "{dtype} {axes:?}");
                        }
                    }
                }
            }
        }
    }
}
