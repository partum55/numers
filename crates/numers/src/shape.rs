//! Shape manipulation, zero-copy views, broadcasting, joining, and splitting on [`Array`].

#![forbid(unsafe_code)]

use crate::array::Array;
use crate::array::ArrayMut;
use crate::dtype::{Casting, DType, Item, can_cast, promote_types};
use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::element::{Cast, RawBool};
use crate::kernels::shape::{join_into, joined, repeated, rolled, tiled};
use crate::layout::{
    Dims, MAX_NDIM, Order, Strides, axis_order, broadcast_many, checked_count, contiguous_strides,
    normalize_axes, resolve_axis,
};

/// Resolves a shape specification that may contain a single `-1` wildcard (or any other negative
/// number, as in NumPy) against `total` elements.
pub fn resolve_shape(raw: &[i64], total: usize) -> Result<Vec<usize>> {
    if raw.len() > MAX_NDIM {
        return Err(Error::TooManyDims(raw.len()));
    }
    let mut neg_idx = None;
    let mut known = 1usize;
    let mut out = vec![0usize; raw.len()];
    for (i, &d) in raw.iter().enumerate() {
        if d < 0 {
            if neg_idx.is_some() {
                return Err(Error::value("can only specify one unknown dimension"));
            }
            neg_idx = Some(i);
        } else {
            let du = d as usize;
            known = known.checked_mul(du).ok_or(Error::InvalidValue)?;
            out[i] = du;
        }
    }
    if let Some(idx) = neg_idx {
        if known == 0 || !total.is_multiple_of(known) {
            return Err(Error::LengthMismatch {
                data: total,
                shape: known,
            });
        }
        out[idx] = total / known;
    } else if known != total {
        return Err(Error::LengthMismatch {
            data: total,
            shape: known,
        });
    }
    Ok(out)
}

/// Returns `Some(Order::C)` or `Some(Order::F)` if `a`'s non-trivial axes follow C or F order,
/// or `None` for any mixed layout.
pub fn memory_order(a: &Array) -> Option<Order> {
    let shape = a.shape();
    let ndim = shape.len();
    if ndim <= 1 {
        return Some(Order::C);
    }
    let strides = a.element_strides();
    let order = axis_order(ndim, &[&strides[..ndim]]).ok()?;
    let mut long = order.iter().copied().filter(|&i| shape[i] != 1);
    if long.clone().is_sorted() {
        Some(Order::C)
    } else if long.by_ref().rev().is_sorted() {
        Some(Order::F)
    } else {
        None
    }
}

/// Attempts zero-copy stride computation for reshaping `old_shape`/`old_strides` into `new_shape`.
pub(crate) fn view_reshape_strides(
    old_shape: &[usize],
    old_strides: &[isize],
    elem_size: usize,
    new_shape: &[usize],
    order: Order,
) -> Option<Strides> {
    if new_shape.len() > MAX_NDIM {
        return None;
    }
    let total = checked_count(old_shape)?;
    if total == 0 {
        return contiguous_strides(new_shape, elem_size, order).ok();
    }
    let f_order = order == Order::F;
    let mut expected = elem_size as isize;
    let is_contig = if f_order {
        (0..old_shape.len()).all(|i| {
            let ok = old_shape[i] == 1 || old_strides[i] == expected;
            expected = expected.saturating_mul(old_shape[i] as isize);
            ok
        })
    } else {
        (0..old_shape.len()).rev().all(|i| {
            let ok = old_shape[i] == 1 || old_strides[i] == expected;
            expected = expected.saturating_mul(old_shape[i] as isize);
            ok
        })
    };
    if is_contig {
        return contiguous_strides(new_shape, elem_size, order).ok();
    }

    let mut chunks = [(0usize, 0isize); MAX_NDIM];
    let mut n_chunks = 0usize;
    let mut push_chunk = |d: usize, st: isize| {
        if d == 1 {
            return;
        }
        if n_chunks > 0 && st == chunks[n_chunks - 1].1 * chunks[n_chunks - 1].0 as isize {
            chunks[n_chunks - 1].0 *= d;
        } else {
            chunks[n_chunks] = (d, st);
            n_chunks += 1;
        }
    };
    if f_order {
        for i in 0..old_shape.len() {
            push_chunk(old_shape[i], old_strides[i]);
        }
    } else {
        for i in (0..old_shape.len()).rev() {
            push_chunk(old_shape[i], old_strides[i]);
        }
    }

    let mut out = Strides::filled(new_shape.len(), 0).ok()?;
    let mut chunk_idx = 0usize;
    let mut rem = if n_chunks > 0 { chunks[0].0 } else { 1 };
    let mut stride = if n_chunks > 0 {
        chunks[0].1
    } else {
        elem_size as isize
    };
    let step_axis = |i: usize,
                     chunk_idx: &mut usize,
                     rem: &mut usize,
                     stride: &mut isize,
                     out: &mut Strides|
     -> bool {
        let d = new_shape[i];
        if d == 1 {
            out[i] = *stride;
            return true;
        }
        if *rem == 1 {
            *chunk_idx += 1;
            if *chunk_idx >= n_chunks {
                return false;
            }
            *rem = chunks[*chunk_idx].0;
            *stride = chunks[*chunk_idx].1;
        }
        if !rem.is_multiple_of(d) {
            return false;
        }
        out[i] = *stride;
        *stride *= d as isize;
        *rem /= d;
        true
    };
    if f_order {
        for i in 0..new_shape.len() {
            if !step_axis(i, &mut chunk_idx, &mut rem, &mut stride, &mut out) {
                return None;
            }
        }
    } else {
        for i in (0..new_shape.len()).rev() {
            if !step_axis(i, &mut chunk_idx, &mut rem, &mut stride, &mut out) {
                return None;
            }
        }
    }
    Some(out)
}

/// Reshapes `a` to `shape` in `order`, returning a zero-copy view when possible unless
/// `copy == Some(true)`. Fails if `copy == Some(false)` and a copy would be needed.
pub fn reshape(a: &Array, shape: &[usize], order: Order, copy: Option<bool>) -> Result<Array> {
    if shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(shape.len()));
    }
    let need = checked_count(shape).ok_or(Error::InvalidValue)?;
    if need != a.len() {
        return Err(Error::LengthMismatch {
            data: a.len(),
            shape: need,
        });
    }
    if copy != Some(true)
        && let Some(strides) =
            view_reshape_strides(a.shape(), a.strides(), a.dtype().size(), shape, order)
    {
        return a.view(0, shape, &strides);
    }
    if copy == Some(false) {
        return Err(Error::value(
            "Unable to avoid creating a copy while reshaping.",
        ));
    }
    let copied = a.try_copy(order)?;
    let strides = contiguous_strides(shape, a.dtype().size(), order)?;
    copied.view(0, shape, &strides)
}

impl Array {
    /// Reshapes `self` to `raw` (resolving at most one `-1` wildcard) in `order`, returning a
    /// zero-copy view when strides allow it and copying otherwise.
    pub fn reshape_copy(&self, raw: &[i64], order: Order) -> Result<Array> {
        let shape = resolve_shape(raw, self.len())?;
        reshape(self, &shape, order, None)
    }

    /// Flattens `self` to 1-D in `order`, returning a view when contiguous in `order` or copying
    /// otherwise.
    pub fn ravel(&self, order: Order) -> Result<Array> {
        let total = self.len();
        let es = self.dtype().size();
        if total > 0 && order == Order::C && self.is_c_contiguous() {
            return self.view(0, &[total], &[es as isize]);
        }
        let is_view = view_reshape_strides(self.shape(), self.strides(), es, &[total], order)
            .is_some_and(|s| total < 2 || s[0] == es as isize);
        reshape(self, &[total], order, (!is_view).then_some(true))
    }

    /// Flattens `self` to 1-D in `order`, always returning a fresh copy.
    ///
    /// # Panics
    /// If there is no memory for the copy; [`Array::try_flatten`] reports that instead.
    pub fn flatten(&self, order: Order) -> Array {
        self.try_flatten(order).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Array::flatten`], failing if there is no memory for the copy.
    pub fn try_flatten(&self, order: Order) -> Result<Array> {
        reshape(self, &[self.len()], order, Some(true))
    }

    /// Permutes axes of `self` (reversing them when `axes` is `None`). Always a zero-copy view.
    pub fn transpose(&self, axes: Option<&[isize]>) -> Result<Array> {
        match axes {
            None => Ok(self.t()),
            Some(ax) => {
                if ax.len() != self.ndim() {
                    return Err(Error::NotAPermutation);
                }
                let norm = normalize_axes(ax, self.ndim()).map_err(|e| match e {
                    Error::InvalidValue => Error::NotAPermutation,
                    other => other,
                })?;
                self.permute(&norm)
            }
        }
    }

    /// Swaps `axis1` and `axis2` without copying.
    pub fn swapaxes(&self, axis1: isize, axis2: isize) -> Result<Array> {
        let ndim = self.ndim();
        let ax1 = resolve_axis(axis1, ndim)?;
        let ax2 = resolve_axis(axis2, ndim)?;
        let mut axes = Dims::filled(ndim, 0)?;
        for (i, slot) in axes.iter_mut().enumerate() {
            *slot = i;
        }
        axes.swap(ax1, ax2);
        self.permute(&axes)
    }

    /// Moves axes in `source` to `destination` without copying.
    pub fn moveaxis(&self, source: &[isize], destination: &[isize]) -> Result<Array> {
        let ndim = self.ndim();
        if source.len() != destination.len() {
            return Err(Error::ShapeMismatch);
        }
        let src = normalize_axes(source, ndim).map_err(|e| match e {
            Error::InvalidValue => Error::NotAPermutation,
            other => other,
        })?;
        let dst = normalize_axes(destination, ndim).map_err(|e| match e {
            Error::InvalidValue => Error::NotAPermutation,
            other => other,
        })?;
        let mut seen_s = [false; MAX_NDIM];
        let mut seen_d = [false; MAX_NDIM];
        for (&s, &d) in src.iter().zip(dst.iter()) {
            seen_s[s] = true;
            seen_d[d] = true;
        }
        let mut axes = Dims::filled(ndim, 0)?;
        for (&s, &d) in src.iter().zip(dst.iter()) {
            axes[d] = s;
        }
        let mut rem = (0..ndim).filter(|i| !seen_s[*i]);
        for (i, slot) in axes.iter_mut().enumerate() {
            if !seen_d[i] {
                *slot = rem.next().expect("remaining axes match");
            }
        }
        self.permute(&axes)
    }

    /// Rolls `axis` backwards until it lies before `start`, without copying.
    pub fn rollaxis(&self, axis: isize, start: isize) -> Result<Array> {
        let ndim = self.ndim();
        let ax = resolve_axis(axis, ndim)?;
        let start = if start < 0 {
            start + ndim as isize
        } else {
            start
        };
        let start =
            usize::try_from(start)
                .ok()
                .filter(|&s| s <= ndim)
                .ok_or(Error::AxisOutOfRange {
                    axis: start.unsigned_abs(),
                    ndim,
                })?;
        if ax == start || ax + 1 == start {
            return Ok(self.clone());
        }
        let mut axes: Vec<usize> = (0..ndim).collect();
        axes.remove(ax);
        let ins = if start > ax { start - 1 } else { start };
        axes.insert(ins, ax);
        self.permute(&axes)
    }

    /// Removes axes of length 1 without copying.
    pub fn squeeze(&self, axes: Option<&[isize]>) -> Result<Array> {
        let shape = self.shape();
        let strides = self.strides();
        let ndim = shape.len();
        let mut drop = [false; MAX_NDIM];
        match axes {
            None => {
                for (i, &d) in shape.iter().enumerate() {
                    drop[i] = d == 1;
                }
            }
            Some(ax_list) => {
                let norm = normalize_axes(ax_list, ndim)?;
                for &ax in norm.iter() {
                    if shape[ax] != 1 {
                        return Err(Error::value(
                            "cannot select an axis to squeeze out which has size not equal to one",
                        ));
                    }
                    drop[ax] = true;
                }
            }
        }
        let mut ns = Vec::with_capacity(ndim);
        let mut nst = Vec::with_capacity(ndim);
        for i in 0..ndim {
            if !drop[i] {
                ns.push(shape[i]);
                nst.push(strides[i]);
            }
        }
        self.view(0, &ns, &nst)
    }

    /// Inserts axes of length 1 at `axes` without copying.
    pub fn expand_dims(&self, axes: &[isize]) -> Result<Array> {
        let shape = self.shape();
        let strides = self.strides();
        let out_ndim = shape.len() + axes.len();
        if out_ndim > MAX_NDIM {
            return Err(Error::TooManyDims(out_ndim));
        }
        let norm = normalize_axes(axes, out_ndim).map_err(|e| match e {
            Error::InvalidValue => Error::value("repeated axis"),
            e => e,
        })?;
        let mut inserted = [false; MAX_NDIM];
        for &pos in norm.iter() {
            inserted[pos] = true;
        }
        let mut ns = Dims::filled(out_ndim, 0)?;
        let mut nst = Strides::filled(out_ndim, 0)?;
        let mut j = 0usize;
        for i in 0..out_ndim {
            if inserted[i] {
                ns[i] = 1;
                nst[i] = 0;
            } else {
                ns[i] = shape[j];
                nst[i] = strides[j];
                j += 1;
            }
        }
        self.view(0, &ns, &nst)
    }

    /// Reverses elements along `axes` (all axes when `None`) without copying.
    pub fn flip(&self, axes: Option<&[isize]>) -> Result<Array> {
        let ndim = self.ndim();
        let ax_list: Dims = match axes {
            None => {
                let mut d = Dims::filled(ndim, 0)?;
                for (i, slot) in d.iter_mut().enumerate() {
                    *slot = i;
                }
                d
            }
            Some(raw) => normalize_axes(raw, ndim)?,
        };
        let shape = self.shape();
        let mut strides = crate::layout::Strides::try_from_slice(self.strides())?;
        let mut delta = 0isize;
        let empty = self.is_empty();
        for &ax in ax_list.iter() {
            if !empty && shape[ax] > 1 {
                delta += (shape[ax] as isize - 1) * strides[ax];
            }
            strides[ax] = -strides[ax];
        }
        self.view(delta, shape, &strides)
    }

    /// Rotates `self` by `k * 90` degrees in the `(axes.0, axes.1)` plane without copying.
    pub fn rot90(&self, k: isize, axes: (isize, isize)) -> Result<Array> {
        let ndim = self.ndim();
        if ndim < 2 {
            return Err(Error::ShapeMismatch);
        }
        let a0 = resolve_axis(axes.0, ndim)?;
        let a1 = resolve_axis(axes.1, ndim)?;
        if a0 == a1 {
            return Err(Error::value("Axes must be different."));
        }
        let mut shape = self.shape().to_vec();
        let mut strides = self.strides().to_vec();
        let mut delta = 0isize;
        let empty = self.is_empty();
        let mut flip_one = |ax: usize, st: &mut [isize]| {
            if !empty && shape[ax] > 1 {
                delta += (shape[ax] as isize - 1) * st[ax];
            }
            st[ax] = -st[ax];
        };
        match k.rem_euclid(4) {
            0 => {}
            1 => {
                flip_one(a1, &mut strides);
                shape.swap(a0, a1);
                strides.swap(a0, a1);
            }
            2 => {
                flip_one(a0, &mut strides);
                flip_one(a1, &mut strides);
            }
            _ => {
                flip_one(a0, &mut strides);
                shape.swap(a0, a1);
                strides.swap(a0, a1);
            }
        }
        self.view(delta, &shape, &strides)
    }

    /// Shifts elements along `axes` (or the flattened array when `None`) by `shift`.
    pub fn roll(&self, shift: &[isize], axes: Option<&[isize]>) -> Result<Array> {
        match axes {
            None => {
                if shift.len() != 1 {
                    return Err(Error::InvalidValue);
                }
                let flat = self.ravel(Order::C)?;
                let out_flat = rolled(&flat, &[shift[0]])?;
                reshape(&out_flat, self.shape(), Order::C, None)
            }
            Some(ax_list) => {
                if shift.is_empty() || (shift.len() != 1 && shift.len() != ax_list.len()) {
                    return Err(Error::ShapeMismatch);
                }
                let mut total_shifts = [0isize; MAX_NDIM];
                for (i, &raw_ax) in ax_list.iter().enumerate() {
                    let ax = resolve_axis(raw_ax, self.ndim())?;
                    let sh = if shift.len() == 1 { shift[0] } else { shift[i] };
                    // Modulo the length, so that large shifts do not overflow.
                    let n = self.shape()[ax].max(1) as isize;
                    total_shifts[ax] = (total_shifts[ax] + sh.rem_euclid(n)) % n;
                }
                rolled(self, &total_shifts[..self.ndim()])
            }
        }
    }

    /// Convenience single-shift version of [`Array::roll`].
    pub fn roll_axis(&self, shift: isize, axis: Option<isize>) -> Result<Array> {
        match axis {
            None => self.roll(&[shift], None),
            Some(ax) => self.roll(&[shift], Some(&[ax])),
        }
    }

    /// Repeats elements along `axis` (or the flattened array when `None`) according to `repeats`.
    pub fn repeat(&self, repeats: &[usize], axis: Option<isize>) -> Result<Array> {
        let (src, ax) = match axis {
            None => (self.ravel(Order::C)?, 0usize),
            Some(ax) => (self.clone(), resolve_axis(ax, self.ndim())?),
        };
        let shape = src.shape();
        if repeats.len() != 1 && repeats.len() != shape[ax] {
            return Err(Error::Value(format!(
                "operands could not be broadcast together with shape ({},) ({},)",
                shape[ax],
                repeats.len()
            )));
        }
        let fits = |n: &usize| *n <= isize::MAX as usize;
        let too_large = || Error::value("total number of repeats is too large");
        let new_len = if repeats.len() == 1 {
            shape[ax]
                .checked_mul(repeats[0])
                .filter(fits)
                .ok_or_else(too_large)?
        } else {
            repeats
                .iter()
                .try_fold(0usize, |acc, &r| acc.checked_add(r))
                .filter(fits)
                .ok_or_else(too_large)?
        };
        let mut out_shape = shape.to_vec();
        out_shape[ax] = new_len;
        repeated(&src, &out_shape, ax, repeats)
    }

    /// Tiles `self` according to `reps`.
    pub fn tile(&self, reps: &[usize]) -> Result<Array> {
        let ndim = self.ndim().max(reps.len());
        if ndim > MAX_NDIM {
            return Err(Error::TooManyDims(ndim));
        }
        if ndim == 0 {
            return self.try_copy(Order::C);
        }
        let mut out_shape = vec![1usize; ndim];
        let a_lead = ndim - self.ndim();
        let r_lead = ndim - reps.len();
        for (i, &d) in self.shape().iter().enumerate() {
            out_shape[a_lead + i] *= d;
        }
        for (i, &r) in reps.iter().enumerate() {
            out_shape[r_lead + i] = out_shape[r_lead + i]
                .checked_mul(r)
                .ok_or(Error::InvalidValue)?;
        }
        tiled(self, &out_shape)
    }
}

/// Promotes `a` to at least 1 dimension without copying.
pub fn atleast_1d(a: &Array) -> Result<Array> {
    if a.ndim() == 0 {
        a.view(0, &[1], &[0])
    } else {
        Ok(a.clone())
    }
}

/// Promotes `a` to at least 2 dimensions without copying.
pub fn atleast_2d(a: &Array) -> Result<Array> {
    match a.ndim() {
        0 => a.view(0, &[1, 1], &[0, 0]),
        1 => a.view(0, &[1, a.shape()[0]], &[0, a.strides()[0]]),
        _ => Ok(a.clone()),
    }
}

/// Promotes `a` to at least 3 dimensions without copying.
pub fn atleast_3d(a: &Array) -> Result<Array> {
    match a.ndim() {
        0 => a.view(0, &[1, 1, 1], &[0, 0, 0]),
        1 => a.view(0, &[1, a.shape()[0], 1], &[0, a.strides()[0], 0]),
        2 => a.view(
            0,
            &[a.shape()[0], a.shape()[1], 1],
            &[a.strides()[0], a.strides()[1], 0],
        ),
        _ => Ok(a.clone()),
    }
}

/// Promotes `a` to at least `target_nd` dimensions without copying.
pub fn atleast_nd(a: &Array, target_nd: usize) -> Result<Array> {
    if target_nd > MAX_NDIM {
        return Err(Error::TooManyDims(target_nd));
    }
    match target_nd {
        0 => Ok(a.clone()),
        1 => atleast_1d(a),
        2 => atleast_2d(a),
        3 => atleast_3d(a),
        n if a.ndim() >= n => Ok(a.clone()),
        n => {
            let lead = n - a.ndim();
            let mut shape = Vec::with_capacity(n);
            let mut strides = Vec::with_capacity(n);
            shape.resize(lead, 1);
            strides.resize(lead, 0);
            shape.extend_from_slice(a.shape());
            strides.extend_from_slice(a.strides());
            a.view(0, &shape, &strides)
        }
    }
}

/// Broadcasts `arrays` to a common shape as zero-copy views, read-only unless the shape stays.
pub fn broadcast_arrays(arrays: &[&Array]) -> Result<Vec<Array>> {
    if arrays.is_empty() {
        return Err(Error::Empty);
    }
    let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
    let target = broadcast_many(&shapes)?;
    if checked_count(&target).is_none() {
        return Err(Error::InvalidValue);
    }
    arrays
        .iter()
        .map(|a| {
            let mut view = a.broadcast_to(&target)?;
            // One that has the shape already stays writeable, as in NumPy.
            if *a.shape() != *target {
                view.set_read_only();
            }
            Ok(view)
        })
        .collect()
}

/// Mode for [`join`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinMode {
    Concatenate(Option<isize>),
    Stack(isize),
    Vstack,
    Hstack,
    Dstack,
    ColumnStack,
}

fn cast_real_to<I: Item + Cast<f64> + Cast<O>, O: Item>(a: &Array) -> Result<Array> {
    a.map_unary::<I, O>(|x| Cast::<O>::cast(x))
}

fn cast_real_to_c64<I: Item + Cast<f64>>(a: &Array) -> Result<Array> {
    a.map_unary::<I, Complex<f32>>(|x| Complex::new(Cast::<f64>::cast(x) as f32, 0.0))
}

fn cast_real_to_c128<I: Item + Cast<f64>>(a: &Array) -> Result<Array> {
    a.map_unary::<I, Complex<f64>>(|x| Complex::new(Cast::<f64>::cast(x), 0.0))
}

/// Casts `a` to `dtype`, supporting all 13 numeric types (disallowing complex-to-real and opaque).
pub(crate) fn cast_array(a: &Array, dtype: DType) -> Result<Array> {
    let from = a.dtype();
    if from == dtype {
        return Ok(a.clone());
    }
    if !from.is_numeric() || !dtype.is_numeric() {
        return crate::element::cast(a, dtype);
    }
    // `astype` has the loops that find what a cast loses.
    if crate::signals::watched_cast(from, dtype).is_some() {
        return a.astype(dtype);
    }
    if dtype == DType::Bool {
        return match from {
            DType::Bool => Ok(a.clone()),
            DType::I8 => a.map_unary::<i8, RawBool>(|x| RawBool::from(x != 0)),
            DType::U8 => a.map_unary::<u8, RawBool>(|x| RawBool::from(x != 0)),
            DType::I16 => a.map_unary::<i16, RawBool>(|x| RawBool::from(x != 0)),
            DType::U16 => a.map_unary::<u16, RawBool>(|x| RawBool::from(x != 0)),
            DType::I32 => a.map_unary::<i32, RawBool>(|x| RawBool::from(x != 0)),
            DType::U32 => a.map_unary::<u32, RawBool>(|x| RawBool::from(x != 0)),
            DType::I64 => a.map_unary::<i64, RawBool>(|x| RawBool::from(x != 0)),
            DType::U64 => a.map_unary::<u64, RawBool>(|x| RawBool::from(x != 0)),
            DType::F16 => {
                a.map_unary::<crate::half::f16, RawBool>(|x| RawBool::from(x.to_f32() != 0.0))
            }
            DType::F32 => a.map_unary::<f32, RawBool>(|x| RawBool::from(x != 0.0)),
            DType::F64 => a.map_unary::<f64, RawBool>(|x| RawBool::from(x != 0.0)),
            DType::C64 => {
                a.map_unary::<Complex<f32>, RawBool>(|z| RawBool::from(z.re != 0.0 || z.im != 0.0))
            }
            DType::C128 => {
                a.map_unary::<Complex<f64>, RawBool>(|z| RawBool::from(z.re != 0.0 || z.im != 0.0))
            }
            crate::dtype::not_numeric!() => unreachable!(),
        };
    }
    if from.is_complex() && !dtype.is_complex() {
        return Err(Error::CastError { from, to: dtype });
    }
    if from == DType::F16 || dtype == DType::F16 {
        return a.astype(dtype);
    }
    if from == DType::C64 && dtype == DType::C128 {
        return a.map_unary::<Complex<f32>, Complex<f64>>(|z| {
            Complex::new(f64::from(z.re), f64::from(z.im))
        });
    }
    if from == DType::C128 && dtype == DType::C64 {
        return a
            .map_unary::<Complex<f64>, Complex<f32>>(|z| Complex::new(z.re as f32, z.im as f32));
    }
    macro_rules! dispatch_to {
        ($src_ty:ty) => {
            match dtype {
                DType::I8 => cast_real_to::<$src_ty, i8>(a),
                DType::U8 => cast_real_to::<$src_ty, u8>(a),
                DType::I16 => cast_real_to::<$src_ty, i16>(a),
                DType::U16 => cast_real_to::<$src_ty, u16>(a),
                DType::I32 => cast_real_to::<$src_ty, i32>(a),
                DType::U32 => cast_real_to::<$src_ty, u32>(a),
                DType::I64 => cast_real_to::<$src_ty, i64>(a),
                DType::U64 => cast_real_to::<$src_ty, u64>(a),
                DType::F32 => cast_real_to::<$src_ty, f32>(a),
                DType::F64 => cast_real_to::<$src_ty, f64>(a),
                DType::C64 => cast_real_to_c64::<$src_ty>(a),
                DType::C128 => cast_real_to_c128::<$src_ty>(a),
                DType::Bool | DType::F16 | crate::dtype::not_numeric!() => unreachable!(),
            }
        };
    }
    match from {
        DType::Bool => dispatch_to!(RawBool),
        DType::I8 => dispatch_to!(i8),
        DType::U8 => dispatch_to!(u8),
        DType::I16 => dispatch_to!(i16),
        DType::U16 => dispatch_to!(u16),
        DType::I32 => dispatch_to!(i32),
        DType::U32 => dispatch_to!(u32),
        DType::I64 => dispatch_to!(i64),
        DType::U64 => dispatch_to!(u64),
        DType::F32 => dispatch_to!(f32),
        DType::F64 => dispatch_to!(f64),
        DType::F16 | DType::C64 | DType::C128 | crate::dtype::not_numeric!() => unreachable!(),
    }
}

fn common_join_dtype(arrays: &[&Array]) -> Result<DType> {
    let mut common = arrays[0].dtype();
    if arrays.iter().all(|a| a.dtype().is_numeric()) && arrays.iter().any(|a| a.dtype() != common) {
        // All at once: (int8, uint8, float16) is float16, whatever the order.
        let all: Vec<_> = arrays
            .iter()
            .map(|a| crate::Operand::Array(a.dtype()))
            .collect();
        return crate::dtype::result_type(&all);
    }
    for a in &arrays[1..] {
        // Records promote even with themselves: to the layout without gaps.
        if a.dtype() != common || common.fields().is_some() {
            common = promote_types(common, a.dtype())?;
        }
    }
    Ok(common)
}

/// Joins `arrays` according to `mode`, promoting dtypes when needed.
pub fn join(arrays: &[&Array], mode: JoinMode) -> Result<Array> {
    join_with(arrays, mode, None, None, Casting::SameKind)
}

/// [`join`] with NumPy's `dtype=`, `out=` and `casting=`: every array is cast straight to `dtype`,
/// or to that of `out` (give one of them at most), if `casting` allows it.
///
/// ```
/// use numers::shape::{JoinMode, join_with};
/// use numers::{Array, Casting, DType, Order};
///
/// let (a, b) = (Array::from_vec(vec![1u64 << 63], &[1])?, Array::from_vec(vec![1i8], &[1])?);
/// let mode = JoinMode::Concatenate(Some(0));
/// let mut out = Array::zeros(DType::U64, &[2], Order::C)?;
/// join_with(&[&a, &b], mode, None, Some(out.writer()?), Casting::SameKind).unwrap_err();
/// join_with(&[&a, &b], mode, None, Some(out.writer()?), Casting::Unsafe)?;
/// assert_eq!(out.to_vec::<u64>(), Some(vec![1 << 63, 1]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn join_with(
    arrays: &[&Array],
    mode: JoinMode,
    dtype: Option<DType>,
    out: Option<ArrayMut<'_>>,
    casting: Casting,
) -> Result<Array> {
    let out = out.map(ArrayMut::get);
    if arrays.is_empty() {
        return Err(Error::Empty);
    }
    if dtype.is_some() && out.is_some() {
        return Err(Error::InvalidValue);
    }
    // Numbers of one dtype in rows, one row after another: nothing to work out.
    if dtype.is_none()
        && out.is_none()
        && matches!(mode, JoinMode::Hstack | JoinMode::Concatenate(Some(0 | -1)))
        && let Some(row) = crate::kernels::shape::lined_up(arrays)?
    {
        return Ok(row);
    }
    let target = match dtype.or(out.map(Array::dtype)) {
        // `dtype=str` asks for text as wide as the widest of the arrays needs.
        Some(d @ (DType::Str(0) | DType::Bytes(0))) => {
            let mut widest = d;
            for a in arrays {
                let cast = Array::zeros(a.dtype(), &[0], Order::C)?.astype(d)?.dtype();
                if cast.size() > widest.size() {
                    widest = cast;
                }
            }
            Some(widest)
        }
        target => target,
    };
    let common = match target {
        Some(d) => d,
        None => common_join_dtype(arrays)?,
    };
    if target.is_none() {
        crate::datetime::join_check(arrays, common, casting)?;
    }
    if let Some(a) = arrays
        .iter()
        .find(|a| !can_cast(a.dtype(), common, casting))
        && target.is_some()
    {
        return Err(Error::CastError {
            from: a.dtype(),
            to: common,
        });
    }
    let mut shaped = Vec::with_capacity(arrays.len());
    for &a in arrays {
        let a = match mode {
            JoinMode::Concatenate(None) => a.ravel(Order::C)?,
            JoinMode::Concatenate(Some(_)) => {
                if a.ndim() == 0 {
                    return Err(Error::InvalidValue);
                }
                a.clone()
            }
            JoinMode::Stack(_) => a.clone(),
            JoinMode::Vstack => atleast_2d(a)?,
            JoinMode::Hstack if a.ndim() == 0 => a.view(0, &[1], &[0])?,
            JoinMode::Hstack => a.clone(),
            JoinMode::Dstack => atleast_3d(a)?,
            JoinMode::ColumnStack => match a.ndim() {
                0 => a.view(0, &[1, 1], &[0, 0])?,
                1 => a.view(0, &[a.shape()[0], 1], &[a.strides()[0], 0])?,
                _ => a.clone(),
            },
        };
        let a = if target.is_some() {
            a.astype(common)?
        } else {
            cast_array(&a, common)?
        };
        shaped.push(match out {
            Some(o) if a.may_overlap(o) => a.try_copy(Order::C)?,
            _ => a,
        });
    }

    let axis: usize;
    let mut out_shape: Vec<usize>;
    match mode {
        JoinMode::Stack(raw_ax) => {
            let out_ndim = shaped[0].ndim() + 1;
            if out_ndim > MAX_NDIM {
                return Err(Error::TooManyDims(out_ndim));
            }
            axis = resolve_axis(raw_ax, out_ndim)?;
            let base = shaped[0].shape().to_vec();
            if shaped.iter().any(|a| a.shape() != base.as_slice()) {
                return Err(Error::ShapeMismatch);
            }
            for a in &mut shaped {
                *a = a.expand_dims(&[axis as isize])?;
            }
            out_shape = shaped[0].shape().to_vec();
            out_shape[axis] = shaped.len();
        }
        JoinMode::Hstack => {
            let ndim = shaped[0].ndim();
            axis = usize::from(ndim > 1);
            out_shape = shaped[0].shape().to_vec();
            out_shape[axis] = 0;
            for a in &shaped {
                if a.ndim() != ndim || (0..ndim).any(|i| i != axis && a.shape()[i] != out_shape[i])
                {
                    return Err(Error::ShapeMismatch);
                }
                out_shape[axis] = out_shape[axis]
                    .checked_add(a.shape()[axis])
                    .ok_or_else(crate::memory::too_big)?;
            }
        }
        JoinMode::Concatenate(ax_opt) => {
            let ndim = shaped[0].ndim();
            axis = match ax_opt {
                None => 0,
                Some(ax) => resolve_axis(ax, ndim)?,
            };
            out_shape = shaped[0].shape().to_vec();
            out_shape[axis] = 0;
            for a in &shaped {
                if a.ndim() != ndim || (0..ndim).any(|i| i != axis && a.shape()[i] != out_shape[i])
                {
                    return Err(Error::ShapeMismatch);
                }
                out_shape[axis] = out_shape[axis]
                    .checked_add(a.shape()[axis])
                    .ok_or_else(crate::memory::too_big)?;
            }
        }
        JoinMode::Vstack | JoinMode::Dstack | JoinMode::ColumnStack => {
            axis = match mode {
                JoinMode::Dstack => 2,
                JoinMode::ColumnStack => 1,
                _ => 0,
            };
            let ndim = shaped[0].ndim();
            out_shape = shaped[0].shape().to_vec();
            out_shape[axis] = 0;
            for a in &shaped {
                if a.ndim() != ndim || (0..ndim).any(|i| i != axis && a.shape()[i] != out_shape[i])
                {
                    return Err(Error::ShapeMismatch);
                }
                out_shape[axis] = out_shape[axis]
                    .checked_add(a.shape()[axis])
                    .ok_or_else(crate::memory::too_big)?;
            }
        }
    }

    let out = match out {
        Some(o) if o.shape() != out_shape => {
            return Err(Error::LengthMismatch {
                data: out_shape.iter().product(),
                shape: o.len(),
            });
        }
        Some(o) if !o.is_writeable() => return Err(Error::ReadOnly),
        Some(o) => o.clone(),
        None => return joined(&shaped, common, &out_shape, axis),
    };
    if !out_shape.contains(&0) {
        join_into(&shaped, &out, axis)?;
    }
    Ok(out)
}

/// Concatenates `arrays` along `axis` (or flattens each when `axis` is `None`).
pub fn concatenate(arrays: &[&Array], axis: Option<isize>) -> Result<Array> {
    join(arrays, JoinMode::Concatenate(axis))
}

/// Joins `arrays` of identical shape along a new `axis`.
pub fn stack(arrays: &[&Array], axis: isize) -> Result<Array> {
    join(arrays, JoinMode::Stack(axis))
}

/// Stacks `arrays` vertically (axis 0 after `atleast_2d`).
pub fn vstack(arrays: &[&Array]) -> Result<Array> {
    join(arrays, JoinMode::Vstack)
}

/// Alias for [`vstack`].
pub fn row_stack(arrays: &[&Array]) -> Result<Array> {
    vstack(arrays)
}

/// Stacks `arrays` horizontally (axis 1, or axis 0 for 1-D arrays).
pub fn hstack(arrays: &[&Array]) -> Result<Array> {
    join(arrays, JoinMode::Hstack)
}

/// Stacks `arrays` depth-wise (axis 2 after `atleast_3d`).
pub fn dstack(arrays: &[&Array]) -> Result<Array> {
    join(arrays, JoinMode::Dstack)
}

/// Stacks 1-D arrays as columns into a 2-D array.
pub fn column_stack(arrays: &[&Array]) -> Result<Array> {
    join(arrays, JoinMode::ColumnStack)
}

/// Nested block specification for [`block`].
#[derive(Clone, Debug)]
pub enum Block<'a> {
    Array(&'a Array),
    List(Vec<Block<'a>>),
}

fn inspect_block(b: &Block<'_>, depth: usize) -> Result<(usize, usize, DType)> {
    match b {
        Block::Array(a) => Ok((depth, a.ndim(), a.dtype())),
        Block::List(items) => {
            if items.is_empty() {
                return Err(Error::Empty);
            }
            let (max_depth, mut max_ndim, mut common) = inspect_block(&items[0], depth + 1)?;
            for item in &items[1..] {
                let (d, nd, dt) = inspect_block(item, depth + 1)?;
                if d != max_depth {
                    return Err(Error::ShapeMismatch);
                }
                max_ndim = max_ndim.max(nd);
                if dt != common {
                    common = promote_types(common, dt)?;
                }
            }
            Ok((max_depth, max_ndim, common))
        }
    }
}

fn eval_block(
    b: &Block<'_>,
    depth: usize,
    max_depth: usize,
    final_ndim: usize,
    common: DType,
) -> Result<Array> {
    match b {
        Block::Array(a) => {
            let padded = if a.ndim() < final_ndim {
                let lead = final_ndim - a.ndim();
                let mut shape = Vec::with_capacity(final_ndim);
                let mut strides = Vec::with_capacity(final_ndim);
                shape.resize(lead, 1);
                strides.resize(lead, 0);
                shape.extend_from_slice(a.shape());
                strides.extend_from_slice(a.strides());
                a.view(0, &shape, &strides)?
            } else {
                (*a).clone()
            };
            cast_array(&padded, common)
        }
        Block::List(items) => {
            let parts: Vec<Array> = items
                .iter()
                .map(|item| eval_block(item, depth + 1, max_depth, final_ndim, common))
                .collect::<Result<_>>()?;
            if parts.len() == 1 {
                return Ok(parts.into_iter().next().expect("non-empty"));
            }
            let axis = final_ndim - max_depth + depth;
            let refs: Vec<&Array> = parts.iter().collect();
            concatenate(&refs, Some(axis as isize))
        }
    }
}

/// Whether every array of `b` satisfies `f`.
fn all_blocks(b: &Block<'_>, f: fn(&Array) -> bool) -> bool {
    match b {
        Block::Array(a) => f(a),
        Block::List(items) => items.iter().all(|i| all_blocks(i, f)),
    }
}

/// Assembles an array from nested lists of blocks, matching NumPy's `numpy.block`: every list
/// must be equally deep ([`Error::ShapeMismatch`]) and not empty. The result is in Fortran order
/// when all the blocks are and some are not in C order.
pub fn block(blocks: &Block<'_>) -> Result<Array> {
    let (max_depth, max_ndim, common) = inspect_block(blocks, 0)?;
    let final_ndim = max_depth.max(max_ndim);
    if final_ndim > MAX_NDIM {
        return Err(Error::TooManyDims(final_ndim));
    }
    let fortran =
        all_blocks(blocks, Array::is_f_contiguous) && !all_blocks(blocks, Array::is_c_contiguous);
    let order = if fortran { Order::F } else { Order::C };
    let out = eval_block(blocks, 0, max_depth, final_ndim, common)?;
    // A single block comes back as a view of the input.
    let ours = out.storage().exports() == 0 && std::sync::Arc::strong_count(out.storage()) == 1;
    Ok(if ours && !fortran {
        out
    } else {
        out.try_copy(order)?
    })
}

/// Splits `a` into `sections` equal views along `axis`.
pub fn split(a: &Array, sections: usize, axis: isize) -> Result<Vec<Array>> {
    split_sections(a, sections, axis, true)
}

/// Splits `a` into `sections` views along `axis`. If `equal_only` is true, `shape[axis]` must
/// be divisible by `sections`.
pub fn split_sections(
    a: &Array,
    sections: usize,
    axis: isize,
    equal_only: bool,
) -> Result<Vec<Array>> {
    if sections == 0 {
        return Err(Error::value("number sections must be larger than 0."));
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let len = a.shape()[ax];
    if equal_only && !len.is_multiple_of(sections) {
        return Err(Error::value(
            "array split does not result in an equal division",
        ));
    }
    let base_sz = len / sections;
    let rem = len % sections;
    crate::memory::fits::<Array>(sections)?;
    let mut out = Vec::with_capacity(sections);
    let mut prev = 0usize;
    for i in 0..sections {
        let count = base_sz + usize::from(i < rem);
        out.push(a.slice(ax, prev, 1, count)?);
        prev += count;
    }
    Ok(out)
}

/// Splits `a` into `sections` near-equal views along `axis` (allowing unequal sizes).
pub fn array_split(a: &Array, sections: usize, axis: isize) -> Result<Vec<Array>> {
    split_sections(a, sections, axis, false)
}

/// Splits `a` at explicit `indices` along `axis` into zero-copy views.
pub fn split_indices(a: &Array, indices: &[isize], axis: isize) -> Result<Vec<Array>> {
    let ax = resolve_axis(axis, a.ndim())?;
    let len = a.shape()[ax];
    let mut out = Vec::with_capacity(indices.len() + 1);
    let mut prev = 0usize;
    for &idx in indices {
        let cur = if idx < 0 {
            (idx + len as isize).max(0) as usize
        } else {
            (idx as usize).min(len)
        };
        let count = cur.saturating_sub(prev);
        out.push(a.slice(ax, prev.min(len), 1, count)?);
        prev = cur;
    }
    let count = len.saturating_sub(prev);
    out.push(a.slice(ax, prev.min(len), 1, count)?);
    Ok(out)
}

/// Splits `a` horizontally (along axis 1 if `ndim > 1`, else axis 0) into equal `sections`.
pub fn hsplit(a: &Array, sections: usize) -> Result<Vec<Array>> {
    if a.ndim() == 0 {
        return Err(Error::InvalidValue);
    }
    let ax = isize::from(a.ndim() > 1);
    split_sections(a, sections, ax, true)
}

/// Splits `a` horizontally at explicit `indices`.
pub fn hsplit_indices(a: &Array, indices: &[isize]) -> Result<Vec<Array>> {
    if a.ndim() == 0 {
        return Err(Error::InvalidValue);
    }
    let ax = isize::from(a.ndim() > 1);
    split_indices(a, indices, ax)
}

/// Splits `a` vertically (along axis 0, requiring `ndim >= 2`) into equal `sections`.
pub fn vsplit(a: &Array, sections: usize) -> Result<Vec<Array>> {
    if a.ndim() < 2 {
        return Err(Error::InvalidValue);
    }
    split_sections(a, sections, 0, true)
}

/// Splits `a` vertically at explicit `indices`.
pub fn vsplit_indices(a: &Array, indices: &[isize]) -> Result<Vec<Array>> {
    if a.ndim() < 2 {
        return Err(Error::InvalidValue);
    }
    split_indices(a, indices, 0)
}

/// Splits `a` depth-wise (along axis 2, requiring `ndim >= 3`) into equal `sections`.
pub fn dsplit(a: &Array, sections: usize) -> Result<Vec<Array>> {
    if a.ndim() < 3 {
        return Err(Error::InvalidValue);
    }
    split_sections(a, sections, 2, true)
}

/// Splits `a` depth-wise at explicit `indices`.
pub fn dsplit_indices(a: &Array, indices: &[isize]) -> Result<Vec<Array>> {
    if a.ndim() < 3 {
        return Err(Error::InvalidValue);
    }
    split_indices(a, indices, 2)
}

/// Unstacks `a` along `axis` into zero-copy views with `axis` removed.
pub fn unstack(a: &Array, axis: isize) -> Result<Vec<Array>> {
    if a.ndim() == 0 {
        return Err(Error::InvalidValue);
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let shape = a.shape();
    let strides = a.strides();
    let len = shape[ax];
    let mut ns = shape.to_vec();
    ns.remove(ax);
    let st_ax = strides[ax];
    let mut nst = strides.to_vec();
    nst.remove(ax);
    let mut out = crate::memory::room(len)?;
    for i in 0..len {
        let delta = if ns.contains(&0) {
            0
        } else {
            i as isize * st_ax
        };
        out.push(a.view(delta, &ns, &nst)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> Array {
        Array::from_vec(v, shape).unwrap()
    }

    #[test]
    fn reshape_copy_views_and_ravel_flatten() {
        let a = arr((0..12i64).collect(), &[3, 4]);
        let r = a.reshape_copy(&[2, -1], Order::C).unwrap();
        assert!(Arc::ptr_eq(r.storage(), a.storage()));
        assert_eq!(r.shape(), &[2, 6]);

        let r_f = a.reshape_copy(&[-1, 2], Order::F).unwrap();
        assert!(!Arc::ptr_eq(r_f.storage(), a.storage()));
        assert_eq!(r_f.shape(), &[6, 2]);
        assert!(r_f.is_f_contiguous());
        assert_eq!(
            r_f.to_vec::<i64>().unwrap(),
            [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]
        );

        let rav = a.ravel(Order::C).unwrap();
        assert!(Arc::ptr_eq(rav.storage(), a.storage()));
        assert_eq!(rav.shape(), &[12]);

        let fl = a.flatten(Order::C);
        assert!(!Arc::ptr_eq(fl.storage(), a.storage()));
        assert_eq!(fl.to_vec::<i64>().unwrap(), (0..12).collect::<Vec<_>>());

        let t = a.transpose(None).unwrap();
        assert!(Arc::ptr_eq(t.storage(), a.storage()));
        assert_eq!(t.shape(), &[4, 3]);
        assert!(!Arc::ptr_eq(
            t.ravel(Order::C).unwrap().storage(),
            a.storage()
        ));
        assert!(reshape(&t, &[12], Order::C, Some(false)).is_err());

        assert!(a.reshape_copy(&[-1, -1], Order::C).is_err());
        assert!(a.reshape_copy(&[5, -1], Order::C).is_err());
    }

    #[test]
    fn axis_reordering_flip_rot90_and_10d_64d() {
        let a = arr((0..24i32).collect(), &[2, 3, 4]);
        let sw = a.swapaxes(0, -1).unwrap();
        assert!(Arc::ptr_eq(sw.storage(), a.storage()));
        assert_eq!(sw.shape(), &[4, 3, 2]);

        let mv = a.moveaxis(&[0, -1], &[-1, 0]).unwrap();
        assert_eq!(mv.shape(), &[4, 3, 2]);
        let rl = a.rollaxis(2, 0).unwrap();
        assert_eq!(rl.shape(), &[4, 2, 3]);

        let exp = a.expand_dims(&[0, -1]).unwrap();
        assert!(Arc::ptr_eq(exp.storage(), a.storage()));
        assert_eq!(exp.shape(), &[1, 2, 3, 4, 1]);
        let sq = exp.squeeze(None).unwrap();
        assert_eq!(sq.shape(), &[2, 3, 4]);
        assert!(a.squeeze(Some(&[0])).is_err());

        let m = arr((0..6i64).collect(), &[2, 3]);
        let flp = m.flip(Some(&[-1])).unwrap();
        assert!(Arc::ptr_eq(flp.storage(), m.storage()));
        assert_eq!(flp.to_vec::<i64>().unwrap(), [2, 1, 0, 5, 4, 3]);

        let rot = m.rot90(1, (0, 1)).unwrap();
        assert_eq!(rot.shape(), &[3, 2]);
        assert_eq!(rot.to_vec::<i64>().unwrap(), [2, 5, 1, 4, 0, 3]);

        let s10 = [2, 1, 2, 1, 2, 1, 2, 1, 1, 3];
        let a10 = Array::from_vec((0..48i32).collect(), &s10).unwrap();
        let t10 = a10.transpose(None).unwrap();
        assert_eq!(t10.shape(), &[3, 1, 1, 2, 1, 2, 1, 2, 1, 2]);
        let f10 = a10.flip(Some(&[0, -1])).unwrap();
        assert_eq!(
            f10.get_scalar(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap(),
            crate::Scalar::I32(26)
        );
        let r10 = a10.roll(&[1, -1], Some(&[0, -1])).unwrap();
        assert_eq!(r10.shape(), &s10);
        assert_eq!(
            r10.get_scalar(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap(),
            crate::Scalar::I32(25)
        );

        let mut s64 = [1usize; MAX_NDIM];
        s64[0] = 2;
        s64[63] = 3;
        let a64 = Array::from_vec((0..6i32).collect(), &s64).unwrap();
        let t64 = a64.transpose(None).unwrap();
        assert_eq!(t64.ndim(), 64);
        assert_eq!(t64.shape()[0], 3);
        assert_eq!(t64.shape()[63], 2);

        let f64 = a64.flip(Some(&[-1])).unwrap();
        assert_eq!(f64.to_vec::<i32>().unwrap(), [2, 1, 0, 5, 4, 3]);
        let r64 = a64.roll(&[1], Some(&[-1])).unwrap();
        assert_eq!(r64.to_vec::<i32>().unwrap(), [2, 0, 1, 5, 3, 4]);
        let sq64 = a64.squeeze(None).unwrap();
        assert_eq!(sq64.shape(), &[2, 3]);

        let sp64 = split(&a64, 3, -1).unwrap();
        assert_eq!(sp64.len(), 3);
        assert_eq!(sp64[1].shape()[63], 1);
        let tile64 = a64.tile(&[1, 2]).unwrap();
        assert_eq!(tile64.shape()[63], 6);

        let cat64 = concatenate(&[&a64, &a64], Some(0)).unwrap();
        assert_eq!(cat64.ndim(), 64);
        assert_eq!(cat64.shape()[0], 4);
        let mut s63 = [1usize; 63];
        s63[62] = 2;
        let a63 = Array::zeros(DType::I32, &s63, Order::C).unwrap();
        let st64 = stack(&[&a63, &a63], 0).unwrap();
        assert_eq!(st64.ndim(), 64);
        assert_eq!(st64.shape()[0], 2);
        let blk64 = block(&Block::List(vec![Block::Array(&a64), Block::Array(&a64)])).unwrap();
        assert_eq!(blk64.ndim(), 64);
        assert_eq!(blk64.shape()[63], 6);
    }

    #[test]
    fn join_stack_block_split_and_repeat_tile() {
        let a = arr(vec![1i32, 2], &[2]);
        let b = arr(vec![3.0f64, 4.0], &[2]);
        let cat = concatenate(&[&a, &b], Some(0)).unwrap();
        assert_eq!(cat.dtype(), DType::F64);
        assert_eq!(cat.to_vec::<f64>().unwrap(), [1.0, 2.0, 3.0, 4.0]);

        let st = stack(&[&a, &a], 1).unwrap();
        assert_eq!(st.shape(), &[2, 2]);
        assert_eq!(st.to_vec::<i32>().unwrap(), [1, 1, 2, 2]);

        assert_eq!(vstack(&[&a, &a]).unwrap().shape(), &[2, 2]);
        assert_eq!(row_stack(&[&a, &a]).unwrap().shape(), &[2, 2]);
        assert_eq!(hstack(&[&a, &a]).unwrap().shape(), &[4]);
        assert_eq!(dstack(&[&a, &a]).unwrap().shape(), &[1, 2, 2]);
        assert_eq!(
            column_stack(&[&a, &a]).unwrap().to_vec::<i32>().unwrap(),
            [1, 1, 2, 2]
        );

        let m1 = arr(vec![1i32, 2, 3, 4], &[2, 2]);
        let m2 = arr(vec![5i32, 6], &[2, 1]);
        let m3 = arr(vec![7i32, 8, 9], &[1, 3]);
        let blk = block(&Block::List(vec![
            Block::List(vec![Block::Array(&m1), Block::Array(&m2)]),
            Block::List(vec![Block::Array(&m3)]),
        ]))
        .unwrap();
        assert_eq!(blk.shape(), &[3, 3]);
        assert_eq!(blk.to_vec::<i32>().unwrap(), [1, 2, 5, 3, 4, 6, 7, 8, 9]);

        let m = arr((0..12i32).collect(), &[3, 4]);
        let hs = hsplit(&m, 2).unwrap();
        assert_eq!(hs[0].to_vec::<i32>().unwrap(), [0, 1, 4, 5, 8, 9]);
        let vs = vsplit_indices(&m, &[1, 2]).unwrap();
        assert_eq!(vs.len(), 3);
        let asp = array_split(&arr(vec![0, 1, 2, 3, 4], &[5]), 2, 0).unwrap();
        assert_eq!(asp[0].len(), 3);
        assert_eq!(asp[1].len(), 2);

        let un = unstack(&m, 0).unwrap();
        assert_eq!(un.len(), 3);
        assert_eq!(un[2].to_vec::<i32>().unwrap(), [8, 9, 10, 11]);

        assert_eq!(
            arr(vec![1, 2], &[2])
                .repeat(&[2, 3], Some(0))
                .unwrap()
                .to_vec::<i32>()
                .unwrap(),
            [1, 1, 2, 2, 2]
        );
        assert_eq!(
            arr(vec![1, 2], &[2])
                .tile(&[2, 2])
                .unwrap()
                .to_vec::<i32>()
                .unwrap(),
            [1, 2, 1, 2, 1, 2, 1, 2]
        );
    }

    #[test]
    fn opaque_and_complex_support() {
        let d = DType::opaque(8, 8).unwrap();
        let op = Array::zeros(d, &[2, 3], Order::C).unwrap();
        assert_eq!(op.reshape_copy(&[3, 2], Order::C).unwrap().shape(), &[3, 2]);
        assert_eq!(op.transpose(None).unwrap().shape(), &[3, 2]);
        assert_eq!(op.flip(Some(&[0])).unwrap().shape(), &[2, 3]);
        assert_eq!(op.rot90(1, (0, 1)).unwrap().shape(), &[3, 2]);
        assert_eq!(op.roll(&[1], Some(&[1])).unwrap().shape(), &[2, 3]);
        assert_eq!(op.repeat(&[2], Some(0)).unwrap().shape(), &[4, 3]);
        assert_eq!(op.tile(&[2, 2]).unwrap().shape(), &[4, 6]);
        assert_eq!(concatenate(&[&op, &op], Some(0)).unwrap().shape(), &[4, 3]);
        assert_eq!(stack(&[&op, &op], 0).unwrap().shape(), &[2, 2, 3]);
        assert_eq!(split(&op, 2, 0).unwrap().len(), 2);
        assert_eq!(op.ravel(Order::C).unwrap().shape(), &[6]);
        assert_eq!(op.flatten(Order::F).shape(), &[6]);
        assert_eq!(op.swapaxes(0, 1).unwrap().shape(), &[3, 2]);
        assert_eq!(op.moveaxis(&[0], &[1]).unwrap().shape(), &[3, 2]);
        assert_eq!(op.rollaxis(1, 0).unwrap().shape(), &[3, 2]);
        assert_eq!(
            op.expand_dims(&[0]).unwrap().squeeze(None).unwrap().shape(),
            &[2, 3]
        );
        assert_eq!(broadcast_arrays(&[&op]).unwrap()[0].shape(), &[2, 3]);
        assert_eq!(unstack(&op, 0).unwrap().len(), 2);
        assert_eq!(
            block(&Block::List(vec![Block::Array(&op), Block::Array(&op)]))
                .unwrap()
                .shape(),
            &[2, 6]
        );

        let c = arr(
            vec![Complex::new(1.0f32, 2.0), Complex::new(3.0, -4.0)],
            &[2],
        );
        let f = arr(vec![5.0f64, 6.0], &[2]);
        let joined = concatenate(&[&c, &f], Some(0)).unwrap();
        assert_eq!(joined.dtype(), DType::C128);
        assert_eq!(joined.shape(), &[4]);
        assert_eq!(
            joined.get_scalar(&[2]).unwrap(),
            crate::Scalar::C128(Complex::new(5.0, 0.0))
        );
    }
}
