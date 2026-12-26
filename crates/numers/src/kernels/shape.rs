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
        return unsafe { copy_tiles(shape, src, strides, dst, elem_size, near) };
    }
    // SAFETY: the rows lie in `src`, and take their places in `dst` one after the other.
    walk::lines(shape, [strides], |_, [off]| unsafe {
        let row = src.offset(off);
        copy_run(dst, elem_size as isize, row, step, last, elem_size);
        dst = dst.add(last * elem_size);
    });
}

/// Rows and columns of the tiles of [`copy_tiles`].
const TILE: usize = 32;

/// Copies 4 rows of `width` elements of 8 bytes, which lie one after the other along the rows and
/// `from` bytes apart along the columns of `src`, to rows `to` bytes apart. False, with nothing
/// done, where the processor has no AVX2.
///
/// # Safety
/// All of these elements are valid at `src` and `dst`, and none of one is one of the other.
#[inline(always)]
unsafe fn turn_4_rows(src: *const u8, from: isize, dst: *mut u8, to: isize, width: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;

        /// # Safety
        /// As for the function around, and the processor has AVX2.
        #[target_feature(enable = "avx2")]
        unsafe fn turn(src: *const u8, from: isize, dst: *mut u8, to: isize, width: usize) {
            let whole = width & !3;
            for col in (0..whole as isize).step_by(4) {
                // SAFETY: columns `col..col + 4` of the 4 rows.
                unsafe {
                    let load = |k: isize| _mm256_loadu_pd(src.offset((col + k) * from).cast());
                    let store = |k: isize, x| {
                        _mm256_storeu_pd(dst.offset(k * to + col * 8).cast(), x);
                    };
                    let (a, b, c, d) = (load(0), load(1), load(2), load(3));
                    let (ab, cd) = (_mm256_unpacklo_pd(a, b), _mm256_unpacklo_pd(c, d));
                    let (ab_, cd_) = (_mm256_unpackhi_pd(a, b), _mm256_unpackhi_pd(c, d));
                    store(0, _mm256_permute2f128_pd::<0x20>(ab, cd));
                    store(1, _mm256_permute2f128_pd::<0x20>(ab_, cd_));
                    store(2, _mm256_permute2f128_pd::<0x31>(ab, cd));
                    store(3, _mm256_permute2f128_pd::<0x31>(ab_, cd_));
                }
            }
            for k in 0..4 {
                // SAFETY: the columns that are left of row `k`.
                unsafe {
                    let src = src.offset(whole as isize * from + k * 8);
                    let dst = dst.offset(k * to + whole as isize * 8);
                    copy_typed::<u64>(dst, 8, src, from, width - whole);
                }
            }
        }
        if walk::level() > walk::Level::Generic {
            // SAFETY: the caller's promises; the level has AVX2.
            unsafe { turn(src, from, dst, to, width) };
            return true;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (src, from, dst, to, width);
    false
}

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
/// of either side is used up before it is dropped, and on threads.
///
/// # Safety
/// As for [`copy_strided_c`]; `shape` has no zeros, and `near` is not its last axis.
unsafe fn copy_tiles(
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
                let width = TILE.min(shape[last] - left);
                let (s, d) = (
                    s + left as isize * strides[last],
                    d + (left * elem_size) as isize,
                );
                // SAFETY: every axis is indexed within `shape`, for which the caller vouches on
                // both sides.
                unsafe {
                    let (src, dst) = (src.offset(s), dst.offset(d));
                    let place = |row: usize| {
                        let row = row as isize;
                        (src.offset(row * strides[near]), dst.offset(row * out[near]))
                    };
                    let mut row = rows.start;
                    if elem_size == 8 && strides[near] == 8 {
                        while row + 4 <= rows.end {
                            let (s, d) = place(row);
                            if !turn_4_rows(s, strides[last], d, out[near], width) {
                                break;
                            }
                            row += 4;
                        }
                    }
                    for row in row..rows.end {
                        let (s, d) = place(row);
                        copy_run(d, elem_size as isize, s, strides[last], width, elem_size);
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
    // SAFETY: each run lies in both arrays.
    walk::walk(shape, [dst.1, src.1], |at, len, step| unsafe {
        let (d, s) = (dst.0.offset(at[0]), src.0.offset(at[1]));
        copy_run(d, step[0], s, step[1], len, elem_size);
    });
}

/// Copies `n` elements of `es` bytes from `src` (byte stride `ss`) to `dst` (byte stride `sd`):
/// one `memcpy` when both are contiguous, typed loads and stores for the usual sizes otherwise
/// (a `memcpy` per element of a size known only at run time is a call each).
///
/// # Safety
/// `src` and `dst` must be valid for `n` elements with their strides and not overlap.
#[inline]
unsafe fn copy_run(dst: *mut u8, sd: isize, src: *const u8, ss: isize, n: usize, es: usize) {
    let e = es as isize;
    // SAFETY: the caller's promises.
    unsafe {
        if sd == e && ss == e {
            dst.copy_from_nonoverlapping(src, n * es);
            return;
        }
        match es {
            1 => copy_typed::<u8>(dst, sd, src, ss, n),
            2 => copy_typed::<u16>(dst, sd, src, ss, n),
            4 => copy_typed::<u32>(dst, sd, src, ss, n),
            8 => copy_typed::<u64>(dst, sd, src, ss, n),
            16 => copy_typed::<u128>(dst, sd, src, ss, n),
            _ => {
                for i in 0..n as isize {
                    dst.offset(i * sd)
                        .copy_from_nonoverlapping(src.offset(i * ss), es);
                }
            }
        }
    }
}

/// [`copy_run`] for elements of type `T`.
///
/// # Safety
/// As for [`copy_run`], with `size_of::<T>()`-byte elements.
#[inline(always)]
unsafe fn copy_typed<T: Copy>(dst: *mut u8, sd: isize, src: *const u8, ss: isize, n: usize) {
    for i in 0..n as isize {
        // SAFETY: the caller's promises.
        unsafe {
            let v = src.offset(i * ss).cast::<T>().read_unaligned();
            dst.offset(i * sd).cast::<T>().write_unaligned(v);
        }
    }
}

/// Each of `n` elements of `src` (byte stride `ss`), `r` times in a row, into `dst` (byte stride
/// `sd`), for elements of type `T`.
///
/// # Safety
/// `src` must be valid for `n` elements and `dst` for `n * r`, not overlapping.
#[inline(always)]
unsafe fn repeat_typed<T: Copy>(
    dst: *mut u8,
    sd: isize,
    src: *const u8,
    ss: isize,
    n: usize,
    r: usize,
) {
    let mut o = 0isize;
    for j in 0..n as isize {
        // SAFETY: the caller's promises.
        unsafe {
            let v = src.offset(j * ss).cast::<T>().read_unaligned();
            for _ in 0..r {
                dst.offset(o * sd).cast::<T>().write_unaligned(v);
                o += 1;
            }
        }
    }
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
                if let [r] = *repeats {
                    // One count for all: typed loops for the usual sizes.
                    match elem_size {
                        1 => repeat_typed::<u8>(dp, sd, sp, sa, n, r),
                        2 => repeat_typed::<u16>(dp, sd, sp, sa, n, r),
                        4 => repeat_typed::<u32>(dp, sd, sp, sa, n, r),
                        8 => repeat_typed::<u64>(dp, sd, sp, sa, n, r),
                        16 => repeat_typed::<u128>(dp, sd, sp, sa, n, r),
                        _ => {
                            for j in 0..n as isize {
                                let src_elem = sp.offset(j * sa);
                                for k in 0..r as isize {
                                    dp.offset((j * r as isize + k) * sd)
                                        .copy_from_nonoverlapping(src_elem, elem_size);
                                }
                            }
                        }
                    }
                    continue;
                }
                let mut out_j = 0isize;
                for (j, &r) in repeats.iter().enumerate() {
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
        // The source line, whole, as many times as it fits.
        for t in 0..last / last_src {
            let at = (t * last_src) as isize * sd_last;
            copy_run(dp.offset(at), sd_last, sp, ss_last, last_src, elem_size);
        }
    });
}

/// Safe wrapper copying `src` into `dst` (matching dtype and shape, guarding overlap).
pub(crate) fn copy_into(src: &crate::Array, dst: &crate::Array) -> Result<()> {
    let (from, to) = (src.dtype(), dst.dtype());
    if from != to && from.allocated() == to.allocated() && src.shape() == dst.shape() {
        // One of the two is text without width, whose elements are all empty.
        if to.size() == 0 {
            return Ok(());
        }
        let empty = crate::Array::zeros(to, &[], crate::Order::C)?;
        return copy_into(&empty.broadcast_to(dst.shape())?, dst);
    }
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
    // Strings move into the table of `dst`.
    let rehomed;
    let src = if dst.dtype().is_vstring() {
        rehomed = crate::vstring::rehome(src, dst)?;
        &rehomed
    } else {
        src
    };
    if let Some(done) = crate::structured::copy_fields(src, dst) {
        return done;
    }
    let owned;
    let safe_src = if dst.may_overlap(src) {
        owned = src.try_copy(crate::Order::C)?;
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

/// `parts`, of one dtype, one after the other along `axis` of `out`, whose length there is the
/// sum of theirs.
pub(crate) fn join_into(parts: &[crate::Array], out: &crate::Array, axis: usize) -> Result<()> {
    let mut at = 0usize;
    for a in parts {
        let len = a.shape()[axis];
        if len > 0 {
            copy_into(a, &out.slice(axis, at, 1, len)?)?;
            at += len;
        }
    }
    match at == out.shape()[axis] {
        true => Ok(()),
        false => Err(Error::ShapeMismatch),
    }
}

/// [`join_into`] a new array of `shape`.
pub(crate) fn joined(
    parts: &[crate::Array],
    dtype: crate::DType,
    shape: &[usize],
    axis: usize,
) -> Result<crate::Array> {
    if shape.contains(&0) {
        return crate::Array::zeros(dtype, shape, crate::Order::C);
    }
    // SAFETY: `join_into` writes every element, or fails and the array is dropped unread.
    let out = unsafe { crate::Array::uninit(dtype, shape, crate::Order::C)? };
    join_into(parts, &out, axis)?;
    Ok(out)
}

/// The elements of `rows` one after another in a new array; `None` unless they are contiguous 1-D
/// arrays of numbers of one native dtype, and few enough for one thread to copy.
pub(crate) fn lined_up(rows: &[&crate::Array]) -> Result<Option<crate::Array>> {
    let dtype = rows[0].dtype();
    let usual = |a: &&crate::Array| a.dtype() == dtype && a.ndim() == 1 && a.is_c_contiguous();
    if !(dtype.is_numeric() && dtype.is_native() && rows.iter().all(usual)) {
        return Ok(None);
    }
    let total: usize = rows.iter().map(|a| a.len()).sum();
    if total * dtype.size() > 1 << 18 {
        return Ok(None);
    }
    // SAFETY: the copies below write all `total` elements.
    let out = unsafe { crate::Array::uninit(dtype, &[total], crate::Order::C)? };
    let mut to = out.as_ptr();
    for a in rows {
        let bytes = a.len() * dtype.size();
        // SAFETY: `a` is contiguous, and `out` is new and has room for it after those before.
        unsafe {
            to.copy_from_nonoverlapping(a.as_ptr().cast_const(), bytes);
            to = to.add(bytes);
        }
    }
    Ok(Some(out))
}

/// [`roll_into`] a new array.
pub(crate) fn rolled(src: &crate::Array, shifts: &[isize]) -> Result<crate::Array> {
    // SAFETY: `roll_into` writes every element, or fails and the array is dropped unread.
    let out = unsafe { crate::Array::uninit(src.dtype(), src.shape(), crate::Order::C)? };
    if src.itemsize() > 0 {
        roll_into(src, &out, shifts)?;
    }
    Ok(out)
}

/// [`repeat_into`] a new array of `shape`.
pub(crate) fn repeated(
    src: &crate::Array,
    shape: &[usize],
    axis: usize,
    repeats: &[usize],
) -> Result<crate::Array> {
    // SAFETY: `repeat_into` writes every element, or fails and the array is dropped unread.
    let out = unsafe { crate::Array::uninit(src.dtype(), shape, crate::Order::C)? };
    if src.itemsize() > 0 {
        repeat_into(src, &out, axis, repeats)?;
    }
    Ok(out)
}

/// [`tile_into`] a new array of `shape`.
pub(crate) fn tiled(src: &crate::Array, shape: &[usize]) -> Result<crate::Array> {
    // SAFETY: `tile_into` writes every element, or fails and the array is dropped unread.
    let out = unsafe { crate::Array::uninit(src.dtype(), shape, crate::Order::C)? };
    if src.itemsize() > 0 {
        tile_into(src, &out)?;
    }
    Ok(out)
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
    crate::vstring::adopt(dst, src);
    let owned;
    let safe_src = if dst.may_overlap(src) {
        owned = src.try_copy(crate::Order::C)?;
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
        // Not `-sh`, which overflows for `isize::MIN`.
        let n = n as isize;
        src_off[ax] = ((n - sh.rem_euclid(n)) % n) as usize;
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
        // Two runs: the end of the source line, then its start.
        unsafe {
            let sp = sp_base.offset(os);
            let dp = dp_base.offset(od);
            let tail = sp.offset(last_off as isize * ss_last);
            copy_run(dp, sd_last, tail, ss_last, last_rem, es);
            copy_run(
                dp.offset(last_rem as isize * sd_last),
                sd_last,
                sp,
                ss_last,
                last_off,
                es,
            );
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
    crate::vstring::adopt(dst, src);
    let owned;
    let safe_src = if dst.may_overlap(src) {
        owned = src.try_copy(crate::Order::C)?;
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
    crate::vstring::adopt(dst, src);
    let owned;
    let safe_src = if dst.may_overlap(src) {
        owned = src.try_copy(crate::Order::C)?;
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

/// The bytes of every `size`-byte part of `src` in reverse order, into `dst`, when both are
/// contiguous in the same order (a byte swap of whole numbers, or of the parts of complex
/// numbers): typed swaps the compiler vectorizes. Returns false, doing nothing, otherwise.
pub(crate) fn byteswap_into(src: &crate::Array, dst: &crate::Array, size: usize) -> bool {
    let contiguous = (src.is_c_contiguous() && dst.is_c_contiguous())
        || (src.is_f_contiguous() && dst.is_f_contiguous());
    if !contiguous
        || src.shape() != dst.shape()
        || src.itemsize() != dst.itemsize()
        || !dst.is_writeable()
        || dst.may_overlap(src)
        || !matches!(size, 1 | 2 | 4 | 8)
        || !src.itemsize().is_multiple_of(size)
    {
        return false;
    }
    let n = src.nbytes() / size;
    let (s, d) = (src.as_ptr().cast_const(), dst.as_ptr());
    // SAFETY: both hold `n * size` contiguous bytes (checked above) and don't overlap.
    unsafe {
        match size {
            1 => d.copy_from_nonoverlapping(s, n),
            2 => swap_typed(s, d, n, u16::swap_bytes),
            4 => swap_typed(s, d, n, u32::swap_bytes),
            _ => swap_typed(s, d, n, u64::swap_bytes),
        }
    }
    true
}

/// `dst.flat[pos[k]] = vals.flat[k % vals.len()]` for C-contiguous `dst` and `vals` of the same
/// dtype, by bytes. The positions must be in range and `vals` non-empty and not overlapping `dst`.
pub(crate) fn put_flat(dst: &crate::Array, pos: &[usize], vals: &crate::Array) {
    let es = dst.itemsize();
    assert!(dst.is_c_contiguous() && vals.is_c_contiguous() && vals.itemsize() == es);
    assert!(!vals.is_empty() && !dst.may_overlap(vals) && dst.is_writeable());
    let (n, len) = (vals.len(), dst.len());
    assert!(pos.iter().all(|&p| p < len));
    let (d, v) = (dst.as_ptr(), vals.as_ptr().cast_const());
    // SAFETY: every position is in range (checked above), and so is `k % n`; contiguous, not
    // overlapping.
    unsafe {
        match es {
            1 => put_typed::<u8>(d, v, pos, n),
            2 => put_typed::<u16>(d, v, pos, n),
            4 => put_typed::<u32>(d, v, pos, n),
            8 => put_typed::<u64>(d, v, pos, n),
            16 => put_typed::<u128>(d, v, pos, n),
            _ => {
                for (k, &p) in pos.iter().enumerate() {
                    d.add(p * es)
                        .copy_from_nonoverlapping(v.add((k % n) * es), es);
                }
            }
        }
    }
}

/// `out.flat[k] = choices[which[k]].flat[k]` for C-contiguous `out` and `choices` of its shape
/// and dtype, by bytes.
pub(crate) fn choose_flat(out: &crate::Array, which: &[u8], choices: &[crate::Array]) {
    let es = out.itemsize();
    assert!(out.is_c_contiguous() && out.is_writeable() && which.len() == out.len());
    assert!(choices.len() <= 8);
    let mut ptrs = [std::ptr::null::<u8>(); 8];
    for (p, c) in ptrs.iter_mut().zip(choices) {
        assert!(c.is_c_contiguous() && c.shape() == out.shape() && c.itemsize() == es);
        assert!(!out.may_overlap(c));
        *p = c.as_ptr().cast_const();
    }
    assert!(which.iter().all(|&w| (w as usize) < choices.len()));
    choices.iter().for_each(|c| crate::vstring::adopt(out, c));
    let d = out.as_ptr();
    // SAFETY: every array holds `which.len()` elements (checked), each `which` names one of them,
    // and `out` overlaps none.
    unsafe {
        match es {
            1 => choose_typed::<u8>(d, which, &ptrs),
            2 => choose_typed::<u16>(d, which, &ptrs),
            4 => choose_typed::<u32>(d, which, &ptrs),
            8 => choose_typed::<u64>(d, which, &ptrs),
            16 => choose_typed::<u128>(d, which, &ptrs),
            _ => {
                for (k, &w) in which.iter().enumerate() {
                    d.add(k * es)
                        .copy_from_nonoverlapping(ptrs[w as usize].add(k * es), es);
                }
            }
        }
    }
}

/// [`choose_flat`] for elements of type `T`.
///
/// # Safety
/// As for [`choose_flat`].
#[inline(always)]
unsafe fn choose_typed<T: Copy>(dst: *mut u8, which: &[u8], ptrs: &[*const u8; 8]) {
    let d = dst.cast::<T>();
    for (k, &w) in which.iter().enumerate() {
        // SAFETY: the caller's promises.
        unsafe {
            d.add(k)
                .write_unaligned(ptrs[w as usize & 7].cast::<T>().add(k).read_unaligned())
        };
    }
}

/// [`put_flat`] for elements of type `T`.
///
/// # Safety
/// As for [`put_flat`].
#[inline(always)]
unsafe fn put_typed<T: Copy>(dst: *mut u8, vals: *const u8, pos: &[usize], n: usize) {
    let (d, v) = (dst.cast::<T>(), vals.cast::<T>());
    // SAFETY: the caller's promises.
    unsafe {
        if n == 1 {
            let x = v.read_unaligned();
            for &p in pos {
                d.add(p).write_unaligned(x);
            }
        } else {
            // The values again and again, without a division for each.
            for part in pos.chunks(n) {
                for (k, &p) in part.iter().enumerate() {
                    d.add(p).write_unaligned(v.add(k).read_unaligned());
                }
            }
        }
    }
}

/// `n` values of `T` from `src` through `f` into `dst`, unaligned.
///
/// # Safety
/// Both must be valid for `n` values and not overlap.
#[inline(always)]
unsafe fn swap_typed<T: Copy>(src: *const u8, dst: *mut u8, n: usize, f: fn(T) -> T) {
    for i in 0..n {
        // SAFETY: the caller's promises.
        unsafe {
            let v = src.cast::<T>().add(i).read_unaligned();
            dst.cast::<T>().add(i).write_unaligned(f(v));
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Array, Order};

    /// Rolls, tiles, repeats, byte swaps, puts and chooses, against element-by-element
    /// definitions, for elements of 1, 2, 4, 8 and 16 bytes and of an odd size, contiguous or not.
    #[test]
    fn runs_of_elements() {
        use crate::IndexMode;
        let n = 24usize;
        let ints = Array::from_vec((0..n as i64).collect::<Vec<_>>(), &[4, 6]).unwrap();
        for dtype in ["i1", "i2", "f4", "i8", "c16", "V3"] {
            let a = match dtype {
                "V3" => {
                    let bytes: Vec<u8> = (0..3 * n).map(|i| (i * 7 % 251) as u8).collect();
                    Array::from_bytes(crate::DType::parse("V3").unwrap(), &[4, 6], &bytes)
                }
                d => ints.astype(crate::DType::parse(d).unwrap()),
            }
            .unwrap();
            let es = a.itemsize();
            for x in [a.clone(), a.t(), a.flip(Some(&[1])).unwrap()] {
                let c = x.copy(Order::C);
                let bytes = c.element_bytes().concat();
                let (r, k) = (x.shape()[0], x.shape()[1]);
                let at = |i: usize, j: usize| &bytes[(i * k + j) * es..(i * k + j + 1) * es];
                let rolled = x
                    .roll(&[1, -2], Some(&[0, 1]))
                    .unwrap()
                    .copy(Order::C)
                    .element_bytes()
                    .concat();
                let tiled = x
                    .tile(&[1, 2])
                    .unwrap()
                    .copy(Order::C)
                    .element_bytes()
                    .concat();
                let repeated = x
                    .repeat(&[3], Some(1))
                    .unwrap()
                    .copy(Order::C)
                    .element_bytes()
                    .concat();
                for i in 0..r {
                    for j in 0..k {
                        let o = (i * k + j) * es;
                        assert_eq!(
                            &rolled[o..o + es],
                            at((i + r - 1) % r, (j + 2) % k),
                            "roll {dtype}"
                        );
                        for t in 0..2 {
                            let o = (i * 2 * k + t * k + j) * es;
                            assert_eq!(&tiled[o..o + es], at(i, j), "tile {dtype}");
                        }
                        for t in 0..3 {
                            let o = (i * 3 * k + j * 3 + t) * es;
                            assert_eq!(&repeated[o..o + es], at(i, j), "repeat {dtype}");
                        }
                    }
                }
            }
            if dtype != "V3" {
                let swapped = crate::manip::byteswap(&a).unwrap().element_bytes().concat();
                let original = a.element_bytes().concat();
                let part = if dtype == "c16" { 8 } else { es };
                for (s, o) in swapped.chunks(part).zip(original.chunks(part)) {
                    assert!(s.iter().eq(o.iter().rev()), "byteswap {dtype}");
                }
                let mut target = a.copy(Order::C);
                let idx = Array::from_vec(vec![5i64, -1, 0, 5, 30], &[5]).unwrap();
                let vals = a.flip(Some(&[1])).unwrap();
                crate::manip::put(target.writer().unwrap(), &idx, &vals, IndexMode::Wrap).unwrap();
                let (t, v) = (
                    target.element_bytes().concat(),
                    vals.copy(Order::C).element_bytes().concat(),
                );
                let val = |k: usize| &v[k * es..(k + 1) * es];
                // Later puts win: 5 gets vals[3], 23 vals[1], 0 vals[2], 6 (30 wrapped) vals[4].
                for (pos, k) in [(5, 3), (23, 1), (0, 2), (6, 4)] {
                    assert_eq!(&t[pos * es..(pos + 1) * es], val(k), "put {dtype}");
                }
                let which =
                    Array::from_vec((0..n as i64).map(|i| i % 3).collect::<Vec<_>>(), &[4, 6])
                        .unwrap();
                let choices = [
                    a.clone(),
                    a.t().copy(Order::C).reshape(&[4, 6]).unwrap(),
                    a.flip(Some(&[0])).unwrap(),
                ];
                let chosen = crate::manip::choose(&which, &choices, IndexMode::Raise)
                    .unwrap()
                    .element_bytes()
                    .concat();
                for p in 0..n {
                    let src = choices[p % 3].copy(Order::C).element_bytes().concat();
                    assert_eq!(
                        &chosen[p * es..(p + 1) * es],
                        &src[p * es..(p + 1) * es],
                        "choose {dtype}"
                    );
                }
            }
        }
    }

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
