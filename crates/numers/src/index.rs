//! Generalized basic, boolean, and fancy indexing on [`Array`].

#![forbid(unsafe_code)]

use std::borrow::Cow;

use crate::array::Array;
use crate::array::ArrayMut;
use crate::dtype::{Casting, DType, INTP, can_cast};
use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::element::RawBool;
use crate::kernels::gather::{Coords, gathered, pick, scatter};
use crate::kernels::manip::{IndexMode, resolve_index};
use crate::kernels::shape::copy_into;
use crate::layout::{
    Dims, Layout, MAX_NDIM, Order, Strides, broadcast_many, checked_count, resolve_axis, shape_text,
};
use crate::manip::{mask_assign, mask_count, mask_select, true_positions, unravel_positions};
use crate::scalar::Scalar;
use crate::shape::cast_array;

/// Single item in an indexing expression (`a[item0, item1, ...]`).
#[derive(Clone, Debug)]
pub enum IndexItem {
    /// Integer index along one axis (selects and collapses that axis).
    Int(isize),
    /// Slice `start:stop:step` along one axis.
    Slice {
        start: Option<isize>,
        stop: Option<isize>,
        step: Option<isize>,
    },
    /// Inserts a size-1 axis (`np.newaxis` / `None`).
    NewAxis,
    /// Expands to as many full slices as needed (`...`). At most one per index.
    Ellipsis,
    /// Boolean mask selecting elements along `mask.ndim()` axes (or adding a 0/1 axis if 0-D).
    BoolMask(Array),
    /// Integer fancy-index array selecting positions along one axis.
    IntArray(Array),
}

/// Result of [`Array::get`].
#[derive(Clone, Debug)]
pub enum IndexOutput {
    Array(Array),
    Scalar(Scalar),
    /// One element of a dtype that [`Scalar`] does not hold (a string, a record), as a 0-d view.
    Element(Array),
}

/// Value accepted by [`Array::set`].
#[derive(Clone, Copy, Debug)]
pub enum IndexValue<'a> {
    Scalar(Scalar),
    Array(&'a Array),
}

enum ExpandedItem<'a> {
    Int(isize),
    Slice {
        start: Option<isize>,
        stop: Option<isize>,
        step: Option<isize>,
    },
    NewAxis,
    /// An ellipsis for no axes, which still parts the index arrays around it.
    Gap,
    BoolMask(&'a Array),
    IntArray(&'a Array),
}

enum NormItem {
    Int(usize),
    Slice {
        start: usize,
        step: isize,
        len: usize,
    },
    NewAxis,
    Gap,
    Fancy(Array),
    Bool0D(bool),
}

fn is_int_index_dtype(d: DType) -> bool {
    matches!(
        d,
        DType::I8
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::U8
            | DType::U16
            | DType::U32
            | DType::U64
    )
}

fn resolve_int(raw: isize, axis: usize, len: usize) -> Result<usize> {
    let pos = if raw < 0 { raw + len as isize } else { raw };
    usize::try_from(pos)
        .ok()
        .filter(|&p| p < len)
        .ok_or(Error::IndexOutOfRange {
            index: raw,
            axis,
            len,
        })
}

fn resolve_slice(
    start: Option<isize>,
    stop: Option<isize>,
    step: Option<isize>,
    len: usize,
) -> Result<(usize, isize, usize)> {
    let step = step.unwrap_or(1);
    if step == 0 {
        return Err(Error::ZeroStep);
    }
    let n = len as isize;
    let clamp_idx = |i: isize, low: isize, high: isize| {
        let resolved = if i < 0 { i + n } else { i };
        resolved.clamp(low, high)
    };
    let (low, high, first, last) = if step > 0 {
        (0, n, 0, n)
    } else {
        (-1, n - 1, n - 1, -1)
    };
    let start_i = start.map_or(first, |i| clamp_idx(i, low, high));
    let stop_i = stop.map_or(last, |i| clamp_idx(i, low, high));
    let dist = if step > 0 {
        stop_i - start_i
    } else {
        start_i - stop_i
    };
    let count = if dist <= 0 {
        0
    } else {
        (dist as usize - 1) / step.unsigned_abs() + 1
    };
    let start_u = if count == 0 { 0 } else { start_i as usize };
    Ok((start_u, step, count))
}

fn expand_ellipsis<'a>(ndim: usize, key: &'a [IndexItem]) -> Result<Vec<ExpandedItem<'a>>> {
    let mut ellipsis_pos = None;
    let mut used_axes = 0usize;
    for (pos, item) in key.iter().enumerate() {
        match item {
            IndexItem::Int(_) | IndexItem::Slice { .. } => used_axes += 1,
            IndexItem::NewAxis => {}
            IndexItem::Ellipsis => {
                if ellipsis_pos.is_some() {
                    return Err(two_ellipses());
                }
                ellipsis_pos = Some(pos);
            }
            IndexItem::BoolMask(mask) => {
                if mask.dtype() != DType::Bool {
                    return Err(Error::IncompatibleDType {
                        expected: DType::Bool,
                        got: mask.dtype(),
                    });
                }
                used_axes += mask.ndim();
            }
            IndexItem::IntArray(arr) => {
                if !is_int_index_dtype(arr.dtype()) {
                    return Err(Error::index(
                        "arrays used as indices must be of integer (or boolean) type",
                    ));
                }
                used_axes += 1;
            }
        }
    }
    if used_axes > ndim {
        return Err(too_many_indices(ndim, used_axes));
    }
    let fill = ndim - used_axes;
    // NumPy's iterator takes fewer than 64 arrays, and no result has more than 64 axes.
    let count = |f: fn(&IndexItem) -> bool| key.iter().filter(|k| f(k)).count();
    if count(|k| matches!(k, IndexItem::BoolMask(_) | IndexItem::IntArray(_))) >= MAX_NDIM {
        return Err(Error::index("too many advanced (array) indices"));
    }
    let mut out = Vec::with_capacity(key.len() + fill);
    let full_slice = || ExpandedItem::Slice {
        start: None,
        stop: None,
        step: None,
    };
    for item in key {
        match item {
            IndexItem::Int(i) => out.push(ExpandedItem::Int(*i)),
            IndexItem::Slice { start, stop, step } => out.push(ExpandedItem::Slice {
                start: *start,
                stop: *stop,
                step: *step,
            }),
            IndexItem::NewAxis => out.push(ExpandedItem::NewAxis),
            IndexItem::Ellipsis => {
                for _ in 0..fill {
                    out.push(full_slice());
                }
                if fill == 0 {
                    out.push(ExpandedItem::Gap);
                }
            }
            IndexItem::BoolMask(m) => out.push(ExpandedItem::BoolMask(m)),
            IndexItem::IntArray(a) => out.push(ExpandedItem::IntArray(a)),
        }
    }
    if ellipsis_pos.is_none() {
        for _ in 0..fill {
            out.push(full_slice());
        }
    }
    Ok(out)
}

/// Whether `key` picks elements by arrays, which gives a new array and not a view.
fn is_advanced(key: &[IndexItem]) -> bool {
    key.iter()
        .any(|k| matches!(k, IndexItem::BoolMask(_) | IndexItem::IntArray(_)))
}

/// The view of `a` that a `key` without arrays gives, and whether it has integers.
fn basic_view(a: &Array, key: &[IndexItem]) -> Result<(Array, bool)> {
    let (shape, strides) = (a.shape(), a.strides());
    let taking = |k: &&IndexItem| matches!(k, IndexItem::Int(_) | IndexItem::Slice { .. });
    let used = key.iter().filter(taking).count();
    let mut dots = key.iter().filter(|k| matches!(k, IndexItem::Ellipsis));
    let open = dots.next().is_none();
    if dots.next().is_some() {
        return Err(two_ellipses());
    }
    if used > shape.len() {
        return Err(too_many_indices(shape.len(), used));
    }
    let fill = shape.len() - used;
    let (mut out_shape, mut out_strides) = (Dims::empty(), Strides::empty());
    let mut ax = 0usize;
    let mut delta = 0isize;
    let mut used_int = false;
    let full = |ax: &mut usize, out_shape: &mut Dims, out_strides: &mut Strides| -> Result<()> {
        for _ in 0..fill {
            out_shape.push(shape[*ax])?;
            out_strides.push(strides[*ax])?;
            *ax += 1;
        }
        Ok(())
    };
    for item in key {
        match *item {
            IndexItem::Int(raw) => {
                let pos = resolve_int(raw, ax, shape[ax])?;
                delta += pos as isize * strides[ax];
                ax += 1;
                used_int = true;
            }
            IndexItem::Slice { start, stop, step } => {
                let (st, sp, count) = resolve_slice(start, stop, step, shape[ax])?;
                if count > 0 {
                    delta += st as isize * strides[ax];
                }
                out_shape.push(count).map_err(too_many_axes)?;
                // Wraps only for a step past the end, where no element is reached by the stride.
                out_strides.push(strides[ax].wrapping_mul(sp))?;
                ax += 1;
            }
            IndexItem::NewAxis => {
                out_shape.push(1).map_err(too_many_axes)?;
                out_strides.push(0)?;
            }
            IndexItem::Ellipsis => {
                full(&mut ax, &mut out_shape, &mut out_strides).map_err(too_many_axes)?;
            }
            IndexItem::BoolMask(_) | IndexItem::IntArray(_) => return Err(Error::InvalidValue),
        }
    }
    if open {
        full(&mut ax, &mut out_shape, &mut out_strides).map_err(too_many_axes)?;
    }
    let delta = if out_shape.contains(&0) { 0 } else { delta };
    let view = a.view_at(delta, Layout::of(out_shape, out_strides)?)?;
    Ok((view, used_int))
}

fn two_ellipses() -> Error {
    Error::index("an index can only have a single ellipsis ('...')")
}

fn too_many_indices(ndim: usize, used: usize) -> Error {
    Error::Index(format!(
        "too many indices for array: array is {ndim}-dimensional, but {used} were indexed"
    ))
}

fn too_many_axes(_: Error) -> Error {
    Error::index("number of dimensions must be within [0, 64]")
}

fn fill_scalar(dst: &Array, val: Scalar) -> Result<()> {
    let val = val.cast_checked(dst.dtype())?;
    if dst.is_empty() {
        return Ok(());
    }
    if dst.ndim() == 0 {
        return dst.write_scalar(&[], val);
    }
    match val {
        Scalar::Datetime(..) | Scalar::Timedelta(..) => {
            copy_into(&Array::from_scalar(val)?.broadcast_to(dst.shape())?, dst)
        }
        Scalar::Bool(v) => {
            let b = RawBool::from(v);
            dst.update_each::<RawBool>(|s| *s = b)
        }
        Scalar::I8(v) => dst.update_each::<i8>(|s| *s = v),
        Scalar::U8(v) => dst.update_each::<u8>(|s| *s = v),
        Scalar::I16(v) => dst.update_each::<i16>(|s| *s = v),
        Scalar::U16(v) => dst.update_each::<u16>(|s| *s = v),
        Scalar::I32(v) => dst.update_each::<i32>(|s| *s = v),
        Scalar::U32(v) => dst.update_each::<u32>(|s| *s = v),
        Scalar::I64(v) => dst.update_each::<i64>(|s| *s = v),
        Scalar::U64(v) => dst.update_each::<u64>(|s| *s = v),
        Scalar::F16(v) => dst.update_each::<crate::half::f16>(|s| *s = v),
        Scalar::F32(v) => dst.update_each::<f32>(|s| *s = v),
        Scalar::F64(v) => dst.update_each::<f64>(|s| *s = v),
        Scalar::C64(v) => dst.update_each::<Complex<f32>>(|s| *s = v),
        Scalar::C128(v) => dst.update_each::<Complex<f64>>(|s| *s = v),
    }
}

pub(crate) fn read_checked_indices(idx_arr: &Array, axis: usize, dim_len: usize) -> Result<Coords> {
    let bad = |at: usize| {
        let index = idx_arr
            .item_flat(at)
            .ok()
            .and_then(|s| s.to_i64())
            .unwrap_or(0);
        Error::IndexOutOfRange {
            index: index as isize,
            axis,
            len: dim_len,
        }
    };
    // Contiguous int64 and int32 indices, the usual kinds, in a loop that the compiler vectorizes.
    if let Some(v) = idx_arr.as_slice::<i64>() {
        return Coords::from_ints(v, dim_len).map_err(bad);
    }
    if let Some(v) = idx_arr.as_slice::<i32>() {
        return Coords::from_ints(v, dim_len).map_err(bad);
    }
    crate::memory::fits::<usize>(idx_arr.len())?;
    let n = idx_arr.len();
    let mut out = Vec::with_capacity(n);
    let mut err: Option<Error> = None;
    let check_signed = |i: i64, err: &mut Option<Error>, out: &mut Vec<usize>| {
        if err.is_some() {
            return;
        }
        let pos = if i < 0 {
            i as i128 + dim_len as i128
        } else {
            i as i128
        };
        if pos < 0 || pos >= dim_len as i128 {
            *err = Some(Error::IndexOutOfRange {
                index: i as isize,
                axis,
                len: dim_len,
            });
        } else {
            out.push(pos as usize);
        }
    };
    let check_unsigned = |u: u64, err: &mut Option<Error>, out: &mut Vec<usize>| {
        if err.is_some() {
            return;
        }
        if u >= dim_len as u64 {
            *err = Some(Error::IndexOutOfRange {
                index: u as isize,
                axis,
                len: dim_len,
            });
        } else {
            out.push(u as usize);
        }
    };
    match idx_arr.dtype() {
        DType::I8 => {
            idx_arr.for_each_strided::<i8>(|v| check_signed(v as i64, &mut err, &mut out))?
        }
        DType::I16 => {
            idx_arr.for_each_strided::<i16>(|v| check_signed(v as i64, &mut err, &mut out))?
        }
        DType::I32 => {
            idx_arr.for_each_strided::<i32>(|v| check_signed(v as i64, &mut err, &mut out))?
        }
        DType::I64 => idx_arr.for_each_strided::<i64>(|v| check_signed(v, &mut err, &mut out))?,
        DType::U8 => {
            idx_arr.for_each_strided::<u8>(|v| check_unsigned(v as u64, &mut err, &mut out))?
        }
        DType::U16 => {
            idx_arr.for_each_strided::<u16>(|v| check_unsigned(v as u64, &mut err, &mut out))?
        }
        DType::U32 => {
            idx_arr.for_each_strided::<u32>(|v| check_unsigned(v as u64, &mut err, &mut out))?
        }
        DType::U64 => idx_arr.for_each_strided::<u64>(|v| check_unsigned(v, &mut err, &mut out))?,
        _ => return Err(Error::InvalidValue),
    }
    if let Some(e) = err {
        return Err(e);
    }
    Coords::new(out, dim_len).map_err(bad)
}

struct AdvancedPlan {
    sub_perm: Array,
    bcast_shape: Vec<usize>,
    final_out_shape: Vec<usize>,
    /// How many of the tail axes come before the broadcast index axes in the result.
    insert_pos: usize,
    coords: Vec<Coords>,
}

fn prepare_advanced(a: &Array, expanded: &[ExpandedItem<'_>]) -> Result<AdvancedPlan> {
    let shape = a.shape();
    let strides = a.strides();
    let mut norm = Vec::with_capacity(expanded.len());
    let mut src_ax = 0usize;
    for item in expanded {
        match *item {
            ExpandedItem::Int(raw) => {
                let pos = resolve_int(raw, src_ax, shape[src_ax])?;
                norm.push(NormItem::Int(pos));
                src_ax += 1;
            }
            ExpandedItem::Slice { start, stop, step } => {
                let (st, sp, count) = resolve_slice(start, stop, step, shape[src_ax])?;
                norm.push(NormItem::Slice {
                    start: st,
                    step: sp,
                    len: count,
                });
                src_ax += 1;
            }
            ExpandedItem::NewAxis => norm.push(NormItem::NewAxis),
            ExpandedItem::Gap => norm.push(NormItem::Gap),
            ExpandedItem::BoolMask(mask) => {
                if mask.ndim() == 0 {
                    let hit = mask.get_scalar(&[])?.to_bool();
                    norm.push(NormItem::Bool0D(hit));
                } else {
                    let mnd = mask.ndim();
                    // NumPy lets a mask without elements select nothing from any axis.
                    let pairs = shape[src_ax..].iter().zip(mask.shape());
                    if let Some((i, (n, m))) =
                        pairs.enumerate().find(|(_, (n, m))| n != m && **m != 0)
                    {
                        return Err(Error::Index(format!(
                            "boolean index did not match indexed array along axis {}; size of axis \
                             is {n} but size of corresponding boolean axis is {m}",
                            src_ax + i
                        )));
                    }
                    let cols = nonzero(mask)?;
                    for col in cols {
                        norm.push(NormItem::Fancy(col));
                    }
                    src_ax += mnd;
                }
            }
            ExpandedItem::IntArray(arr) => {
                norm.push(NormItem::Fancy(arr.clone()));
                src_ax += 1;
            }
        }
    }

    // Beside an index array, an integer is an index array too: `a[0, :, [1, 2]]` has two of them
    // with a slice between.
    let mut adv_positions = Vec::new();
    for (p, item) in norm.iter().enumerate() {
        if !matches!(
            item,
            NormItem::Slice { .. } | NormItem::NewAxis | NormItem::Gap
        ) {
            adv_positions.push(p);
        }
    }
    let contiguous = adv_positions.windows(2).all(|w| w[1] == w[0] + 1);
    let slices_before = norm[..adv_positions[0]]
        .iter()
        .filter(|it| matches!(it, NormItem::Slice { .. } | NormItem::NewAxis))
        .count();
    let insert_pos = if contiguous { slices_before } else { 0 };

    // Build `sub_view` keeping Fancy axes intact and applying Int/Slice/NewAxis.
    let mut sub_delta = 0isize;
    let mut sub_shape = Vec::new();
    let mut sub_strides = Vec::new();
    let mut fancy_axes = Vec::new();
    let mut tail_axes = Vec::new();
    let mut fancy_arrays = Vec::new();
    let mut array_axes = Vec::new();
    let mut adv_shapes: Vec<Vec<usize>> = Vec::new();
    let mut ax_cursor = 0usize;

    for item in &norm {
        match item {
            NormItem::Int(pos) => {
                sub_delta += *pos as isize * strides[ax_cursor];
                ax_cursor += 1;
            }
            NormItem::Slice { start, step, len } => {
                if *len > 0 {
                    sub_delta += *start as isize * strides[ax_cursor];
                }
                tail_axes.push(sub_shape.len());
                sub_shape.push(*len);
                sub_strides.push(strides[ax_cursor] * *step);
                ax_cursor += 1;
            }
            NormItem::NewAxis => {
                tail_axes.push(sub_shape.len());
                sub_shape.push(1);
                sub_strides.push(0);
            }
            NormItem::Fancy(arr) => {
                fancy_axes.push(sub_shape.len());
                sub_shape.push(shape[ax_cursor]);
                sub_strides.push(strides[ax_cursor]);
                fancy_arrays.push(arr.clone());
                array_axes.push(ax_cursor);
                adv_shapes.push(arr.shape().to_vec());
                ax_cursor += 1;
            }
            NormItem::Gap => {}
            NormItem::Bool0D(hit) => {
                adv_shapes.push(vec![usize::from(*hit)]);
            }
        }
    }

    let sub_delta_safe = if sub_shape.contains(&0) { 0 } else { sub_delta };
    let sub_view = a.view(sub_delta_safe, &sub_shape, &sub_strides)?;
    let fancy_count = fancy_axes.len();
    let mut perm = fancy_axes;
    perm.extend_from_slice(&tail_axes);
    let sub_perm = sub_view.permute(&perm)?;

    let shape_refs: Vec<&[usize]> = adv_shapes.iter().map(|s| s.as_slice()).collect();
    let bcast_dims = broadcast_many(&shape_refs).map_err(|e| match e {
        Error::ShapeMismatch => {
            let all: Vec<String> = shape_refs.iter().map(|s| shape_text(s)).collect();
            Error::Index(format!(
                "shape mismatch: indexing arrays could not be broadcast together with shapes {} ",
                all.join(" ")
            ))
        }
        e => e,
    })?;
    let bcast_shape = bcast_dims.to_vec();
    let bcast_len = checked_count(&bcast_shape).ok_or(Error::InvalidValue)?;
    let tail_shape = &sub_perm.shape()[fancy_count..];
    let bcast_ndim = bcast_shape.len();
    let final_ndim = bcast_ndim + tail_shape.len();
    if final_ndim > MAX_NDIM {
        return Err(Error::index("number of dimensions must be within [0, 64]"));
    }

    let mut final_out_shape = Vec::with_capacity(final_ndim);
    final_out_shape.extend_from_slice(&tail_shape[..insert_pos]);
    final_out_shape.extend_from_slice(&bcast_shape);
    final_out_shape.extend_from_slice(&tail_shape[insert_pos..]);

    let mut coords = Vec::with_capacity(fancy_count);
    if bcast_len > 0 {
        for (j, arr) in fancy_arrays.iter().enumerate() {
            let b_idx = arr.broadcast_to(&bcast_shape)?;
            coords.push(read_checked_indices(
                &b_idx,
                array_axes[j],
                sub_perm.shape()[j],
            )?);
        }
    }

    Ok(AdvancedPlan {
        sub_perm,
        bcast_shape,
        final_out_shape,
        insert_pos,
        coords,
    })
}

/// `src` as a value assigned to a target of `shape`: leading axes of length 1 that the target does
/// not have are dropped, the rest broadcasts.
pub(crate) fn broadcast_value(src: &Array, shape: &[usize]) -> Result<Array> {
    let extra = src.ndim().saturating_sub(shape.len());
    if extra > 0 && src.shape()[..extra].iter().all(|&n| n == 1) {
        return src
            .view(0, &src.shape()[extra..], &src.strides()[extra..])?
            .broadcast_to(shape);
    }
    src.broadcast_to(shape)
}

/// The mask of a key that is one bool array covering the leading axes of `a`, the common
/// `a[m]`, which skips the general plan.
fn lone_mask<'a>(a: &Array, key: &'a [IndexItem]) -> Option<&'a Array> {
    match key {
        [IndexItem::BoolMask(m)]
            if m.dtype() == DType::Bool
                && m.ndim() >= 1
                && m.ndim() <= a.ndim()
                && m.shape() == &a.shape()[..m.ndim()] =>
        {
            Some(m)
        }
        _ => None,
    }
}

impl Array {
    /// Generalized NumPy indexing `self[key]`.
    ///
    /// Basic keys (`Int`, `Slice`, `NewAxis`, single `Ellipsis`) return a zero-copy
    /// [`IndexOutput::Array`] view (or [`IndexOutput::Scalar`] when all real axes are collapsed by
    /// `Int` with no `NewAxis`). Keys containing `BoolMask` or `IntArray` gather into a fresh
    /// array following NumPy's broadcasting and subspace placement rules.
    pub fn get(&self, key: &[IndexItem]) -> Result<IndexOutput> {
        if !is_advanced(key) {
            let (view, used_int) = basic_view(self, key)?;
            // NumPy: `a[()]` on a 0-d array (empty key) yields a scalar too; `a[...]` and `a[0, ...]`
            // stay arrays.
            let whole = key.iter().any(|k| matches!(k, IndexItem::Ellipsis));
            if view.ndim() == 0 && (used_int || key.is_empty()) && !whole {
                let dtype = self.dtype();
                if dtype.is_numeric() || dtype.is_time() {
                    return Ok(IndexOutput::Scalar(view.get_scalar(&[])?));
                }
                return Ok(IndexOutput::Element(view));
            }
            return Ok(IndexOutput::Array(view));
        }
        if let [IndexItem::IntArray(at)] = key
            && self.ndim() > 0
            && let Some(out) = take_quickly(self, at, 0)?
        {
            return Ok(IndexOutput::Array(out));
        }
        // Text without a width has no bytes to gather: only the shape matters.
        if matches!(self.dtype(), DType::Str(0) | DType::Bytes(0)) {
            return Ok(
                match Array::zeros(DType::Bool, self.shape(), Order::C)?.get(key)? {
                    IndexOutput::Array(picked) => {
                        IndexOutput::Array(Array::zeros(self.dtype(), picked.shape(), Order::C)?)
                    }
                    other => other,
                },
            );
        }

        if let Some(m) = lone_mask(self, key)
            && let Some(out) = mask_select(self, m)?
        {
            return Ok(IndexOutput::Array(out));
        }
        let plan = prepare_advanced(self, &expand_ellipsis(self.ndim(), key)?)?;
        let out = &plan.final_out_shape;
        if out.contains(&0) {
            return Array::zeros(self.dtype(), out, Order::C).map(IndexOutput::Array);
        }
        gathered(
            &plan.sub_perm,
            &plan.coords,
            out,
            &plan.bcast_shape,
            plan.insert_pos,
        )
        .map(IndexOutput::Array)
    }

    /// NumPy's check of `self[key] = value` where `value` is nested sequences (lists or tuples)
    /// with `value_ndim` levels, not an array: when `key` is basic, so that `self[key]` is a
    /// view, the sequences may not have more axes than the view. `a[0] = [[1, 2]]` on a 2-d `a`
    /// is an error although an array of that shape broadcasts. Fancy and boolean keys have no
    /// such limit.
    pub fn check_sequence_assignment(&self, key: &[IndexItem], value_ndim: usize) -> Result<()> {
        if is_advanced(key) {
            return Ok(());
        }
        let n = basic_view(self, key)?.0.ndim();
        if value_ndim > n {
            return Err(Error::Value(format!(
                "setting an array element with a sequence. The requested array would exceed the \
                 maximum number of dimension of {n}."
            )));
        }
        Ok(())
    }

    /// Generalized NumPy indexed assignment `self[key] = value`.
    ///
    /// Guards against read-only destinations, internal write overlap, and source/destination
    /// aliasing (`a[1:] = a[:-1]`, `a[::-1] = a`, `a[idx] = a[rev_idx]`), and follows NumPy's
    /// sequential last-write-wins semantics for duplicate fancy indices.
    pub fn set(&mut self, key: &[IndexItem], value: IndexValue<'_>) -> Result<()> {
        self.writer()?.set(key, value)
    }

    pub(crate) fn assign_key(&self, key: &[IndexItem], value: IndexValue<'_>) -> Result<()> {
        if !self.is_writeable() {
            return Err(Error::ReadOnly);
        }
        // Text without a width has no bytes to write: only the shapes must fit.
        if let (DType::Str(0) | DType::Bytes(0), IndexValue::Array(src)) = (self.dtype(), &value) {
            let shape = match self.get(key)? {
                IndexOutput::Array(target) => target.shape().to_vec(),
                _ => Vec::new(),
            };
            broadcast_value(src, &shape).map_err(|_| Error::no_broadcast(src.shape(), &shape))?;
            return Ok(());
        }
        if !is_advanced(key) {
            let (target, _) = basic_view(self, key)?;
            if target.has_internal_overlap() {
                return Err(Error::InvalidValue);
            }
            return match value {
                IndexValue::Scalar(s) => fill_scalar(&target, s),
                IndexValue::Array(src) => {
                    let b_src = broadcast_value(src, target.shape())
                        .map_err(|_| Error::no_broadcast(src.shape(), target.shape()))?;
                    if target.is_empty() {
                        return Ok(());
                    }
                    if target.same_layout(&b_src) && target.dtype() == b_src.dtype() {
                        return Ok(());
                    }
                    let safe_src = if target.may_overlap(&b_src) {
                        Cow::Owned(b_src.try_copy(Order::C)?)
                    } else {
                        Cow::Borrowed(&b_src)
                    };
                    let casted = cast_array(&safe_src, target.dtype())?;
                    copy_into(&casted, &target)
                }
            };
        }

        if let Some(m) = lone_mask(self, key)
            && self.is_c_contiguous()
            && self.dtype().is_numeric()
            && let Some(count) = mask_count(m)
        {
            let mut shape = vec![count];
            shape.extend_from_slice(&self.shape()[m.ndim()..]);
            let value = match value {
                IndexValue::Scalar(s) => Some(Array::from_scalar(s.cast_checked(self.dtype())?)?),
                IndexValue::Array(src) => self.assigned(key, src, &shape)?,
            };
            if let Some(value) = value {
                let one = value.len() == 1;
                let value = if one {
                    value.view(0, &[1], &[0])?
                } else {
                    value
                };
                if mask_assign(self, m, &value)? {
                    return Ok(());
                }
            } else {
                return Ok(());
            }
        }
        let plan = prepare_advanced(self, &expand_ellipsis(self.ndim(), key)?)?;
        if plan.sub_perm.has_internal_overlap() {
            return Err(Error::InvalidValue);
        }
        match value {
            IndexValue::Scalar(s) => {
                let val = s.cast_checked(self.dtype())?;
                if plan.final_out_shape.contains(&0) {
                    return Ok(());
                }
                let src = Array::from_scalar(val)?.broadcast_to(&plan.final_out_shape)?;
                scatter(
                    &src,
                    &plan.bcast_shape,
                    plan.insert_pos,
                    &plan.sub_perm,
                    &plan.coords,
                )
            }
            IndexValue::Array(src) => {
                let Some(casted) = self.assigned(key, src, &plan.final_out_shape)? else {
                    return Ok(());
                };
                scatter(
                    &casted,
                    &plan.bcast_shape,
                    plan.insert_pos,
                    &plan.sub_perm,
                    &plan.coords,
                )
            }
        }
    }

    /// The array `src` that `self[key] = src` assigns to an indexing result of `shape`,
    /// broadcast to it and cast to the dtype of `self`; `None` when the result is empty.
    fn assigned(&self, key: &[IndexItem], src: &Array, shape: &[usize]) -> Result<Option<Array>> {
        if let [IndexItem::BoolMask(m)] = key
            && m.ndim() == self.ndim()
            && src.ndim() > 1
        {
            return Err(Error::Type(format!(
                "NumPy boolean array indexing assignment requires a 0 or 1-dimensional \
                 input, input has {} dimensions",
                src.ndim()
            )));
        }
        let b_src = broadcast_value(src, shape).map_err(|_| {
            let (from, to) = (src.shape(), shape);
            Error::Value(match key {
                [IndexItem::BoolMask(m)] if m.ndim() == self.ndim() && from.len() == 1 => {
                    format!(
                        "NumPy boolean array indexing assignment cannot assign {} input \
                         values to the {} output values where the mask is true",
                        from[0], to[0]
                    )
                }
                _ => format!(
                    "shape mismatch: value array of shape {} could not be broadcast to \
                     indexing result of shape {}",
                    shape_text(from),
                    shape_text(to)
                ),
            })
        })?;
        if shape.contains(&0) {
            // Records never become numbers, not even none of them.
            if !can_cast(src.dtype(), self.dtype(), Casting::Unsafe) {
                return Err(Error::CastError {
                    from: src.dtype(),
                    to: self.dtype(),
                });
            }
            return Ok(None);
        }
        let safe_src = if self.may_overlap(&b_src) {
            Cow::Owned(b_src.try_copy(Order::C)?)
        } else {
            Cow::Borrowed(&b_src)
        };
        cast_array(&safe_src, self.dtype()).map(Some)
    }

    /// Takes elements at `indices` along `axis` (or the flattened array when `axis` is `None`).
    pub fn take(&self, indices: &Array, axis: Option<isize>) -> Result<Array> {
        take(self, indices, axis)
    }

    /// Counts how many elements of `self` are non-zero (truthy).
    pub fn count_nonzero(&self) -> Result<usize> {
        count_nonzero(self)
    }

    /// Returns the indices of non-zero elements, one 1-D `INTP` array per axis.
    pub fn nonzero(&self) -> Result<Vec<Array>> {
        nonzero(self)
    }

    /// Returns the flat C-order indices of non-zero elements.
    pub fn flatnonzero(&self) -> Result<Array> {
        flatnonzero(self)
    }
}

fn flat_position(i: isize, len: usize) -> Result<usize> {
    let p = if i < 0 { i + len as isize } else { i };
    usize::try_from(p)
        .ok()
        .filter(|&p| p < len)
        .ok_or_else(|| no_position(i, len))
}

fn no_position(index: isize, len: usize) -> Error {
    Error::Index(format!("index {index} is out of bounds for size {len}"))
}

/// `a.flat[key]`: indexes `a` as if it were 1-d in C order, whatever its layout. Everything but an
/// integer gives a new array, never a view; a mask must have one element for each of `a`'s.
///
/// ```
/// use numers::index::{IndexItem, IndexOutput, flat_get};
/// use numers::{Array, Scalar};
///
/// let a = Array::from_vec(vec![1i64, 2, 3, 4], &[2, 2])?.t();
/// let IndexOutput::Scalar(s) = flat_get(&a, &IndexItem::Int(1))? else { unreachable!() };
/// assert_eq!(s, Scalar::I64(3));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn flat_get(a: &Array, key: &IndexItem) -> Result<IndexOutput> {
    match key {
        IndexItem::Int(i) => {
            let mut rest = flat_position(*i, a.len())?;
            if a.dtype().is_numeric() {
                return a.item_flat(rest).map(IndexOutput::Scalar);
            }
            let mut key = Vec::with_capacity(a.ndim());
            for &n in a.shape().iter().rev() {
                key.push(IndexItem::Int((rest % n) as isize));
                rest /= n;
            }
            key.reverse();
            a.get(&key)
        }
        IndexItem::NewAxis => Err(Error::InvalidValue),
        IndexItem::BoolMask(m) if m.shape() != [a.len()] => Err(Error::ShapeMismatch),
        _ => Ok(
            match a
                .ravel(Order::C)?
                .get(std::slice::from_ref(key))
                .map_err(|e| match e {
                    Error::IndexOutOfRange { index, len, .. } => no_position(index, len),
                    e => e,
                })? {
                IndexOutput::Array(v) if v.shares_storage(a) => {
                    IndexOutput::Array(v.try_copy(Order::C)?)
                }
                new => new,
            },
        ),
    }
}

/// `a.flat[key] = values`: writes through `a`, repeating `values` (in C order, cast to `a`'s
/// dtype) as often as needed. An integer key takes exactly one value; no values change nothing.
///
/// ```
/// use numers::index::{IndexItem, flat_set};
/// use numers::{Array, DType, Order};
///
/// let a = Array::zeros(DType::I64, &[2, 2], Order::C)?;
/// flat_set(&a.t(), &IndexItem::Ellipsis, &Array::from_vec(vec![1i64, 2, 3], &[3])?)?;
/// assert_eq!(a.to_vec::<i64>(), Some(vec![1, 3, 2, 1]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn flat_set(a: &Array, key: &IndexItem, values: &Array) -> Result<()> {
    if !a.is_writeable() {
        return Err(Error::ReadOnly);
    }
    let len = a.len();
    let positions = match key {
        IndexItem::Int(i) => {
            let at = flat_position(*i, len)?;
            if values.len() != 1 {
                return Err(Error::InvalidValue);
            }
            intp_vec_to_array(vec![at], &[1])?
        }
        // ponytail: one position per element of `a`; walk the slice directly if this gets hot.
        _ => match flat_get(&intp_vec_to_array((0..len).collect(), &[len])?, key)? {
            IndexOutput::Array(p) => p,
            _ => return Err(Error::InvalidValue),
        },
    };
    if values.is_empty() {
        return Ok(());
    }
    let values = values.astype(a.dtype())?;
    crate::manip::put(ArrayMut::alias(a), &positions, &values, IndexMode::Raise)
}

/// `a.take(indices, axis)` in one pass over the indices, for numbers in C order (or any 1-d array
/// of them) and `intp` indices in C order, the usual kinds; `None` for others and for an index
/// that is out of range.
fn take_quickly(a: &Array, indices: &Array, axis: usize) -> Result<Option<Array>> {
    if !a.dtype().is_numeric() || !(a.is_c_contiguous() || a.ndim() == 1) || a.is_empty() {
        return Ok(None);
    }
    let Some(at) = indices.as_slice::<i64>() else {
        return Ok(None);
    };
    let mut shape = Dims::try_from_slice(&a.shape()[..axis])?;
    for &n in indices.shape().iter().chain(&a.shape()[axis + 1..]) {
        shape
            .push(n)
            .map_err(|_| Error::TooManyDims(MAX_NDIM + 1))?;
    }
    pick(a, axis, at, &shape)
}

/// Takes elements at `indices` along `axis` (or the flattened array when `axis` is `None`).
pub fn take(a: &Array, indices: &Array, axis: Option<isize>) -> Result<Array> {
    if !is_int_index_dtype(indices.dtype()) {
        return Err(Error::Type(format!(
            "Cannot cast array data from dtype('{}') to dtype('{}') according to the rule 'safe'",
            indices.dtype().name(),
            INTP.name()
        )));
    }
    let (src, ax) = match axis {
        None => (a.ravel(Order::C)?, 0usize),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    if src.shape()[ax] == 0 && !indices.is_empty() {
        let mut shape = src.shape().to_vec();
        shape.splice(ax..=ax, indices.shape().iter().copied());
        // An empty result takes no element, so there is nothing to refuse.
        if shape.iter().product::<usize>() == 0 {
            return Array::zeros(src.dtype(), &shape, Order::C);
        }
        return Err(Error::index(
            "cannot do a non-empty take from an empty axes.",
        ));
    }
    if src.ndim() > 0
        && let Some(out) = take_quickly(&src, indices, ax)?
    {
        return Ok(out);
    }
    let mut key = Vec::with_capacity(src.ndim());
    for i in 0..src.ndim() {
        if i == ax {
            key.push(IndexItem::IntArray(indices.clone()));
        } else {
            key.push(IndexItem::Slice {
                start: None,
                stop: None,
                step: None,
            });
        }
    }
    match src.get(&key)? {
        IndexOutput::Array(arr) => Ok(arr),
        IndexOutput::Scalar(s) => Array::from_scalar(s),
        IndexOutput::Element(e) => Ok(e),
    }
}

/// [`take`] with `mode` for the indices that are out of range (`numpy.take(..., mode=)`). Negative
/// indices count from the end for `Raise` and `Wrap`, and become 0 for `Clip`.
///
/// ```
/// use numers::{Array, IndexMode, index::take_with};
///
/// let a = Array::from_vec(vec![1i64, 2, 3], &[3])?;
/// let at = Array::from_vec(vec![5i64, -7], &[2])?;
/// assert_eq!(take_with(&a, &at, None, IndexMode::Clip)?.to_vec::<i64>(), Some(vec![3, 1]));
/// assert_eq!(take_with(&a, &at, None, IndexMode::Wrap)?.to_vec::<i64>(), Some(vec![3, 3]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn take_with(
    a: &Array,
    indices: &Array,
    axis: Option<isize>,
    mode: IndexMode,
) -> Result<Array> {
    let len = match axis {
        None => a.len(),
        Some(ax) => a.shape()[resolve_axis(ax, a.ndim())?],
    };
    if mode == IndexMode::Raise || len == 0 || !is_int_index_dtype(indices.dtype()) {
        return take(a, indices, axis);
    }
    let mut at = Vec::with_capacity(indices.len());
    indices.astype(DType::I64)?.for_each_strided::<i64>(|i| {
        at.push(resolve_index(i, len, mode).expect("the axis is not empty"));
    })?;
    take(a, &intp_vec_to_array(at, indices.shape())?, axis)
}

/// Counts how many elements of `a` are non-zero (truthy).
pub fn count_nonzero(a: &Array) -> Result<usize> {
    if a.dtype().fields().is_some() {
        return count_nonzero(&crate::structured::truth(a)?);
    }
    if !a.dtype().is_numeric() {
        return count_nonzero(&a.astype(DType::Bool)?);
    }
    if a.is_empty() {
        return Ok(0);
    }
    if let Some(count) = mask_count(a) {
        return Ok(count);
    }
    let mut count = 0usize;
    match a.dtype() {
        DType::Bool => a.for_each_strided::<RawBool>(|x| count += usize::from(bool::from(x)))?,
        DType::I8 => a.for_each_strided::<i8>(|x| count += usize::from(x != 0))?,
        DType::U8 => a.for_each_strided::<u8>(|x| count += usize::from(x != 0))?,
        DType::I16 => a.for_each_strided::<i16>(|x| count += usize::from(x != 0))?,
        DType::U16 => a.for_each_strided::<u16>(|x| count += usize::from(x != 0))?,
        DType::I32 => a.for_each_strided::<i32>(|x| count += usize::from(x != 0))?,
        DType::U32 => a.for_each_strided::<u32>(|x| count += usize::from(x != 0))?,
        DType::I64 => a.for_each_strided::<i64>(|x| count += usize::from(x != 0))?,
        DType::U64 => a.for_each_strided::<u64>(|x| count += usize::from(x != 0))?,
        DType::F16 => {
            a.for_each_strided::<crate::half::f16>(|x| count += usize::from(x.to_f32() != 0.0))?
        }
        DType::F32 => a.for_each_strided::<f32>(|x| count += usize::from(x != 0.0))?,
        DType::F64 => a.for_each_strided::<f64>(|x| count += usize::from(x != 0.0))?,
        DType::C64 => a.for_each_strided::<Complex<f32>>(|z| {
            count += usize::from(z.re != 0.0 || z.im != 0.0)
        })?,
        DType::C128 => a.for_each_strided::<Complex<f64>>(|z| {
            count += usize::from(z.re != 0.0 || z.im != 0.0)
        })?,
        crate::dtype::not_numeric!() => unreachable!(),
    }
    Ok(count)
}

fn intp_vec_to_array(vals: Vec<usize>, shape: &[usize]) -> Result<Array> {
    if INTP == DType::I64 {
        let v: Vec<i64> = vals.into_iter().map(|x| x as i64).collect();
        Array::from_vec(v, shape)
    } else {
        let v: Vec<i32> = vals.into_iter().map(|x| x as i32).collect();
        Array::from_vec(v, shape)
    }
}

/// Returns the indices of non-zero elements of `a`, one 1-D `INTP` array per axis.
pub fn nonzero(a: &Array) -> Result<Vec<Array>> {
    if a.ndim() == 0 {
        return Err(Error::value(
            "Calling nonzero on 0d arrays is not allowed. Use np.atleast_1d(scalar).nonzero() \
             instead.",
        ));
    }
    let ndim = a.ndim();
    let pos = true_positions(a)?;
    let count = pos.len();
    if ndim == 1 {
        return Ok(vec![intp_vec_to_array(pos, &[count])?]);
    }
    unravel_positions(&pos, a.shape())
        .into_iter()
        .map(|c| intp_vec_to_array(c, &[count]))
        .collect()
}

/// Returns the flat C-order indices of non-zero elements of `a`.
pub fn flatnonzero(a: &Array) -> Result<Array> {
    let flat = a.ravel(Order::C)?;
    let mut cols = nonzero(&flat)?;
    Ok(cols.pop().expect("1-D nonzero returns one column"))
}

/// Counts occurrences of non-negative integer values in 1-D `x`.
pub fn bincount(x: &Array, weights: Option<&Array>, minlength: usize) -> Result<Array> {
    if x.ndim() != 1 {
        return Err(Error::InvalidValue);
    }
    if !is_int_index_dtype(x.dtype()) && x.dtype() != DType::Bool {
        return Err(Error::CastError {
            from: x.dtype(),
            to: INTP,
        });
    }
    if let Some(w) = weights
        && (w.shape() != x.shape() || w.dtype().is_complex() || !w.dtype().is_numeric())
    {
        return Err(Error::ShapeMismatch);
    }
    if x.is_empty() {
        return Array::zeros(INTP, &[minlength], Order::C);
    }

    // As int64 in C order, which the usual input is already.
    let wide = match x.dtype() {
        DType::I64 => Cow::Borrowed(x),
        _ => Cow::Owned(x.astype(DType::I64)?),
    };
    let wide = match wide.is_c_contiguous() {
        true => wide,
        false => Cow::Owned(wide.try_copy(Order::C)?),
    };
    let vals = wide.as_slice::<i64>().ok_or(Error::InvalidValue)?;
    let (low, high) = crate::kernels::extra::extent(vals);
    let too_large = || Error::value("'list' argument contains a value too large for bincount");
    if low < 0 {
        // A uint64 beyond int64 wrapped around: too many bins to count.
        if x.dtype() == DType::U64 {
            return Err(too_large());
        }
        return Err(Error::value(
            "'list' argument must have no negative elements",
        ));
    }
    let length = usize::try_from(high)
        .ok()
        .filter(|&high| high < isize::MAX as usize)
        .ok_or_else(too_large)?
        .saturating_add(1)
        .max(minlength);

    crate::memory::fits::<usize>(length)?;
    match weights {
        None => intp_vec_to_array(crate::kernels::extra::counts(vals, length), &[length]),
        Some(w) => {
            let w_f64 = cast_array(w, DType::F64)?;
            let mut sums = vec![0.0f64; length];
            let mut vals = vals.iter();
            w_f64.for_each_strided::<f64>(|weight| {
                if let Some(&v) = vals.next() {
                    sums[v as usize] += weight;
                }
            })?;
            Array::from_vec(sums, &[length])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::Item;

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> Array {
        Array::from_vec(v, shape).unwrap()
    }

    fn bool_arr(v: Vec<bool>, shape: &[usize]) -> Array {
        Array::from_vec(v.into_iter().map(RawBool::from).collect(), shape).unwrap()
    }

    #[test]
    fn basic_indexing_0d_to_64d_and_scalar() {
        let a = arr((0..12i64).collect(), &[3, 4]);
        match a.get(&[IndexItem::Int(-1), IndexItem::Int(2)]).unwrap() {
            IndexOutput::Scalar(s) => assert_eq!(s, Scalar::I64(10)),
            _ => panic!("expected scalar"),
        }

        // With NewAxis it must stay an Array (1-D)
        match a
            .get(&[IndexItem::Int(1), IndexItem::NewAxis, IndexItem::Int(2)])
            .unwrap()
        {
            IndexOutput::Array(v) => {
                assert_eq!(v.shape(), &[1]);
                assert_eq!(v.to_vec::<i64>().unwrap(), [6]);
            }
            _ => panic!("expected array"),
        }

        // Negative step slice + Ellipsis + NewAxis
        match a
            .get(&[
                IndexItem::NewAxis,
                IndexItem::Ellipsis,
                IndexItem::Slice {
                    start: None,
                    stop: None,
                    step: Some(-2),
                },
            ])
            .unwrap()
        {
            IndexOutput::Array(v) => {
                assert!(v.shares_storage(&a));
                assert_eq!(v.shape(), &[1, 3, 2]);
                assert_eq!(v.to_vec::<i64>().unwrap(), [3, 1, 7, 5, 11, 9]);
            }
            _ => panic!("expected array"),
        }

        assert_eq!(
            a.get(&[IndexItem::Ellipsis, IndexItem::Ellipsis])
                .unwrap_err(),
            Error::index("an index can only have a single ellipsis ('...')")
        );
        assert!(matches!(
            a.get(&[IndexItem::Int(5)]).unwrap_err(),
            Error::IndexOutOfRange { .. }
        ));

        let s0 = Array::from_scalar(Scalar::F64(3.5)).unwrap();
        match s0.get(&[IndexItem::Ellipsis]).unwrap() {
            IndexOutput::Array(v) => assert_eq!(v.shape(), &[]),
            _ => panic!("expected 0-D array"),
        }

        let mut s64 = [1usize; MAX_NDIM];
        s64[0] = 2;
        s64[63] = 3;
        let mut a64 = Array::from_vec((0..6i32).collect(), &s64).unwrap();
        match a64
            .get(&[
                IndexItem::Int(1),
                IndexItem::Ellipsis,
                IndexItem::Slice {
                    start: Some(1),
                    stop: None,
                    step: None,
                },
            ])
            .unwrap()
        {
            IndexOutput::Array(v) => {
                assert_eq!(v.ndim(), 63);
                assert_eq!(v.to_vec::<i32>().unwrap(), [4, 5]);
            }
            _ => panic!("expected array"),
        }
        a64.set(
            &[IndexItem::Int(0), IndexItem::Ellipsis, IndexItem::Int(-1)],
            IndexValue::Scalar(Scalar::I32(99)),
        )
        .unwrap();
        assert_eq!(a64.item_flat(2).unwrap(), Scalar::I32(99));
    }

    #[test]
    fn boolean_mask_indexing_1d_2d_0d_and_empty() {
        let a = arr((0..6i64).collect(), &[2, 3]);
        let m2 = bool_arr(vec![true, false, true, false, true, false], &[2, 3]);
        match a.get(&[IndexItem::BoolMask(m2)]).unwrap() {
            IndexOutput::Array(v) => assert_eq!(v.to_vec::<i64>().unwrap(), [0, 2, 4]),
            _ => panic!("expected array"),
        }

        let m1 = bool_arr(vec![false, true], &[2]);
        match a.get(&[IndexItem::BoolMask(m1)]).unwrap() {
            IndexOutput::Array(v) => {
                assert_eq!(v.shape(), &[1, 3]);
                assert_eq!(v.to_vec::<i64>().unwrap(), [3, 4, 5]);
            }
            _ => panic!("expected array"),
        }

        // 0-D bool mask True and False
        let bt = bool_arr(vec![true], &[]);
        let bf = bool_arr(vec![false], &[]);
        match a.get(&[IndexItem::BoolMask(bt)]).unwrap() {
            IndexOutput::Array(v) => assert_eq!(v.shape(), &[1, 2, 3]),
            _ => panic!("expected array"),
        }
        match a.get(&[IndexItem::BoolMask(bf)]).unwrap() {
            IndexOutput::Array(v) => {
                assert_eq!(v.shape(), &[0, 2, 3]);
                assert!(v.is_empty());
            }
            _ => panic!("expected array"),
        }

        // Empty match from 2-D mask
        let me = bool_arr(vec![false; 6], &[2, 3]);
        match a.get(&[IndexItem::BoolMask(me)]).unwrap() {
            IndexOutput::Array(v) => assert_eq!(v.shape(), &[0]),
            _ => panic!("expected array"),
        }
    }

    #[test]
    fn fancy_int_array_adjacent_vs_separated_and_mixed() {
        // Shape (2, 3, 4)
        let a = arr((0..24i64).collect(), &[2, 3, 4]);
        let i0 = arr(vec![0i64, 1], &[2]);
        let i1 = arr(vec![2i64, 0], &[2]);

        // Adjacent advanced indices at [0, 1], slice at 2 -> (2, 4)
        match a
            .get(&[
                IndexItem::IntArray(i0.clone()),
                IndexItem::IntArray(i1.clone()),
                IndexItem::Slice {
                    start: None,
                    stop: None,
                    step: None,
                },
            ])
            .unwrap()
        {
            IndexOutput::Array(v) => {
                assert_eq!(v.shape(), &[2, 4]);
                assert_eq!(v.to_vec::<i64>().unwrap(), [8, 9, 10, 11, 12, 13, 14, 15]);
            }
            _ => panic!("expected array"),
        }

        // Separated by slice: [IntArray(0), Slice(:), IntArray(2)] -> broadcast shape goes to front: (2, 3)
        let i2 = arr(vec![1i64, 3], &[2]);
        match a
            .get(&[
                IndexItem::IntArray(i0.clone()),
                IndexItem::Slice {
                    start: None,
                    stop: None,
                    step: None,
                },
                IndexItem::IntArray(i2.clone()),
            ])
            .unwrap()
        {
            IndexOutput::Array(v) => {
                assert_eq!(v.shape(), &[2, 3]);
                // m=0: a[0, :, 1] = [1, 5, 9]; m=1: a[1, :, 3] = [15, 19, 23]
                assert_eq!(v.to_vec::<i64>().unwrap(), [1, 5, 9, 15, 19, 23]);
            }
            _ => panic!("expected array"),
        }

        // Single fancy index in middle: [Slice(:), IntArray, Int(-1)] -> subspace at slot 1 -> (2, 2)
        match a
            .get(&[
                IndexItem::Slice {
                    start: None,
                    stop: None,
                    step: None,
                },
                IndexItem::IntArray(i1),
                IndexItem::Int(-1),
            ])
            .unwrap()
        {
            IndexOutput::Array(v) => {
                assert_eq!(v.shape(), &[2, 2]);
                // row 0: a[0, [2, 0], 3] = [11, 3]; row 1: a[1, [2, 0], 3] = [23, 15]
                assert_eq!(v.to_vec::<i64>().unwrap(), [11, 3, 23, 15]);
            }
            _ => panic!("expected array"),
        }

        let r = arr(vec![0i64, 1], &[2, 1]);
        let c = arr(vec![0i64, 2, 3], &[1, 3]);
        let m = arr((0..8i64).collect(), &[2, 4]);
        match m
            .get(&[IndexItem::IntArray(r), IndexItem::IntArray(c)])
            .unwrap()
        {
            IndexOutput::Array(v) => {
                assert_eq!(v.shape(), &[2, 3]);
                assert_eq!(v.to_vec::<i64>().unwrap(), [0, 2, 3, 4, 6, 7]);
            }
            _ => panic!("expected array"),
        }
    }

    #[test]
    fn set_overlap_readonly_and_duplicate_last_write_wins() {
        // a[1:] = a[:-1]
        let a = arr(vec![1i64, 2, 3, 4, 5], &[5]);
        let lhs = [IndexItem::Slice {
            start: Some(1),
            stop: None,
            step: None,
        }];
        let rhs_view = match a
            .get(&[IndexItem::Slice {
                start: None,
                stop: Some(-1),
                step: None,
            }])
            .unwrap()
        {
            IndexOutput::Array(v) => v,
            _ => unreachable!(),
        };
        a.assign_key(&lhs, IndexValue::Array(&rhs_view)).unwrap();
        assert_eq!(a.to_vec::<i64>().unwrap(), [1, 1, 2, 3, 4]);

        // a[::-1] = a
        let b = arr(vec![1i64, 2, 3, 4], &[4]);
        let b_clone = b.clone();
        b.assign_key(
            &[IndexItem::Slice {
                start: None,
                stop: None,
                step: Some(-1),
            }],
            IndexValue::Array(&b_clone),
        )
        .unwrap();
        assert_eq!(b.to_vec::<i64>().unwrap(), [4, 3, 2, 1]);

        let mut ro = arr(vec![1i64, 2, 3], &[3]);
        ro.set_read_only();
        assert_eq!(
            ro.assign_key(&[IndexItem::Int(0)], IndexValue::Scalar(Scalar::I64(9)))
                .unwrap_err(),
            Error::ReadOnly
        );

        // Duplicate fancy indices: last write wins
        let c = arr(vec![0i64; 4], &[4]);
        let idx = arr(vec![1i64, 3, 1, 1], &[4]);
        let vals = arr(vec![10i64, 20, 30, 40], &[4]);
        c.assign_key(&[IndexItem::IntArray(idx)], IndexValue::Array(&vals))
            .unwrap();
        assert_eq!(c.to_vec::<i64>().unwrap(), [0, 40, 0, 20]);

        // Overlapping self-mask: mask[mask] = False
        let mask = bool_arr(vec![true, false, true], &[3]);
        let mask_key = mask.clone();
        mask.assign_key(
            &[IndexItem::BoolMask(mask_key)],
            IndexValue::Scalar(Scalar::Bool(false)),
        )
        .unwrap();
        assert!(mask.to_vec::<RawBool>().unwrap() == [RawBool(0); 3]);

        // Fancy self-swap: x[[0, 1]] = x[[1, 0]]
        let x = arr(vec![10i64, 20, 30], &[3]);
        let lhs_idx = arr(vec![0i64, 1], &[2]);
        let rhs_idx = arr(vec![1i64, 0], &[2]);
        let rhs_vals = match x.get(&[IndexItem::IntArray(rhs_idx)]).unwrap() {
            IndexOutput::Array(v) => v,
            _ => unreachable!(),
        };
        x.assign_key(
            &[IndexItem::IntArray(lhs_idx)],
            IndexValue::Array(&rhs_vals),
        )
        .unwrap();
        assert_eq!(x.to_vec::<i64>().unwrap(), [20, 10, 30]);

        // Separated by NewAxis and separated by Int
        let g = arr((0..24i64).collect(), &[2, 3, 4]);
        let i0 = arr(vec![0i64, 1], &[2]);
        let i1 = arr(vec![1i64, 2], &[2]);
        match g
            .get(&[
                IndexItem::IntArray(i0.clone()),
                IndexItem::NewAxis,
                IndexItem::IntArray(i1.clone()),
            ])
            .unwrap()
        {
            IndexOutput::Array(v) => assert_eq!(v.shape(), &[2, 1, 4]),
            _ => panic!("expected array"),
        }
        let g4 = arr((0..24i64).collect(), &[2, 3, 2, 2]);
        let i3 = arr(vec![1i64, 0], &[2]);
        match g4
            .get(&[
                IndexItem::Slice {
                    start: None,
                    stop: None,
                    step: None,
                },
                IndexItem::IntArray(i0),
                IndexItem::Int(1),
                IndexItem::IntArray(i3),
            ])
            .unwrap()
        {
            IndexOutput::Array(v) => assert_eq!(v.shape(), &[2, 2]),
            _ => panic!("expected array"),
        }
        // Out of range on non-empty dim with 0-len tail
        let z = arr(Vec::<i64>::new(), &[3, 0]);
        assert!(matches!(
            z.get(&[IndexItem::IntArray(arr(vec![5i64], &[1]))])
                .unwrap_err(),
            Error::IndexOutOfRange { .. }
        ));
    }

    #[test]
    fn take_nonzero_flatnonzero_count_nonzero_and_bincount() {
        let a = arr(vec![0i32, 5, 7, 0], &[2, 2]);
        assert_eq!(a.count_nonzero().unwrap(), 2);
        let cols = a.nonzero().unwrap();
        assert_eq!(cols[0].to_vec::<i64>().unwrap(), [0, 1]);
        assert_eq!(cols[1].to_vec::<i64>().unwrap(), [1, 0]);
        assert_eq!(a.flatnonzero().unwrap().to_vec::<i64>().unwrap(), [1, 2]);

        let idx = arr(vec![1i64, 0, 1], &[3]);
        let tk = a.take(&idx, Some(1)).unwrap();
        assert_eq!(tk.shape(), &[2, 3]);
        assert_eq!(tk.to_vec::<i32>().unwrap(), [5, 0, 5, 0, 7, 0]);

        let c = arr(
            vec![
                Complex::new(0.0f64, 0.0),
                Complex::new(0.0, 2.0),
                Complex::new(f64::NAN, 0.0),
            ],
            &[3],
        );
        assert_eq!(c.count_nonzero().unwrap(), 2);
        assert_eq!(c.flatnonzero().unwrap().to_vec::<i64>().unwrap(), [1, 2]);

        let bc = bincount(&arr(vec![1i32, 3, 1], &[3]), None, 5).unwrap();
        assert_eq!(bc.to_vec::<i64>().unwrap(), [0, 2, 0, 1, 0]);
        let w = arr(vec![0.5f64, 1.5, 2.0], &[3]);
        let bcw = bincount(&arr(vec![1i32, 3, 1], &[3]), Some(&w), 4).unwrap();
        assert_eq!(bcw.to_vec::<f64>().unwrap(), [0.0, 2.5, 0.0, 1.5]);
    }
}
