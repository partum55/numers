//! Sorting, partitioning, searching, quantiles, and unique elements on [`Array`].

#![forbid(unsafe_code)]

use std::cmp::Ordering;

use crate::array::Array;
use crate::dtype::{DType, INTP, Item, promote_types};
use crate::error::{Error, Result};
use crate::kernels::complex::{Complex, cmp_complex};
use crate::kernels::element::RawBool;
use crate::layout::{CopyOrder, MAX_NDIM, Order, resolve_axis};
use crate::shape::cast_array;

/// Sorting algorithm selection, matching NumPy's `kind=`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortKind {
    Quicksort,
    Mergesort,
    Heapsort,
    Stable,
}

/// Insertion side for [`searchsorted`], matching NumPy's `side=`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchSide {
    Left,
    Right,
}

/// Interpolation method for [`percentile`] and [`quantile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantileMethod {
    Linear,
    Lower,
    Higher,
    Midpoint,
    Nearest,
}

/// Output of [`unique`].
#[derive(Clone, Debug)]
pub struct UniqueResult {
    pub values: Array,
    pub indices: Option<Array>,
    pub inverse: Option<Array>,
    pub counts: Option<Array>,
}

#[inline]
fn cmp_f32(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if a < b {
                Ordering::Less
            } else if a > b {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

#[inline]
fn cmp_f64(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if a < b {
                Ordering::Less
            } else if a > b {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

#[inline]
fn cmp_bool(a: RawBool, b: RawBool) -> Ordering {
    bool::from(a).cmp(&bool::from(b))
}

trait Sortable: Item {
    fn numpy_cmp(a: Self, b: Self) -> Ordering;
    fn is_nan_val(self) -> bool {
        false
    }
    fn to_f64_lossy(self) -> f64 {
        0.0
    }
}

impl Sortable for RawBool {
    #[inline]
    fn numpy_cmp(a: Self, b: Self) -> Ordering {
        cmp_bool(a, b)
    }
    fn to_f64_lossy(self) -> f64 {
        f64::from(bool::from(self))
    }
}

macro_rules! impl_sortable_ord {
    ($($t:ty),*) => {$(
        impl Sortable for $t {
            #[inline]
            fn numpy_cmp(a: Self, b: Self) -> Ordering {
                a.cmp(&b)
            }
            fn to_f64_lossy(self) -> f64 {
                self as f64
            }
        }
    )*};
}
impl_sortable_ord!(i8, u8, i16, u16, i32, u32, i64, u64);

impl Sortable for crate::half::f16 {
    #[inline]
    fn numpy_cmp(a: Self, b: Self) -> Ordering {
        cmp_f32(a.to_f32(), b.to_f32())
    }
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn to_f64_lossy(self) -> f64 {
        self.to_f64()
    }
}

impl Sortable for f32 {
    #[inline]
    fn numpy_cmp(a: Self, b: Self) -> Ordering {
        cmp_f32(a, b)
    }
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn to_f64_lossy(self) -> f64 {
        f64::from(self)
    }
}

impl Sortable for f64 {
    #[inline]
    fn numpy_cmp(a: Self, b: Self) -> Ordering {
        cmp_f64(a, b)
    }
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn to_f64_lossy(self) -> f64 {
        self
    }
}

impl Sortable for Complex<f32> {
    #[inline]
    fn numpy_cmp(a: Self, b: Self) -> Ordering {
        cmp_complex(&a, &b)
    }
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
}

impl Sortable for Complex<f64> {
    #[inline]
    fn numpy_cmp(a: Self, b: Self) -> Ordering {
        cmp_complex(&a, &b)
    }
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
}

macro_rules! with_numeric {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
            DType::Bool => {
                type $t = RawBool;
                $body
            }
            DType::I8 => {
                type $t = i8;
                $body
            }
            DType::U8 => {
                type $t = u8;
                $body
            }
            DType::I16 => {
                type $t = i16;
                $body
            }
            DType::U16 => {
                type $t = u16;
                $body
            }
            DType::I32 => {
                type $t = i32;
                $body
            }
            DType::U32 => {
                type $t = u32;
                $body
            }
            DType::I64 => {
                type $t = i64;
                $body
            }
            DType::U64 => {
                type $t = u64;
                $body
            }
            DType::F16 => {
                type $t = crate::half::f16;
                $body
            }
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
            DType::C64 => {
                type $t = Complex<f32>;
                $body
            }
            DType::C128 => {
                type $t = Complex<f64>;
                $body
            }
            DType::Opaque { .. } | DType::Str(_) | DType::Bytes(_) => {
                return Err(Error::InvalidValue)
            }
        }
    };
}

fn prep_axis(a: &Array, axis: Option<isize>) -> Result<(Array, usize)> {
    match axis {
        None => Ok((a.ravel(Order::C)?, 0)),
        Some(ax) => Ok((a.clone(), resolve_axis(ax, a.ndim())?)),
    }
}

fn resolve_kth(kth: &[isize], len: usize) -> Result<Vec<usize>> {
    let mut at = Vec::with_capacity(kth.len());
    for &i in kth {
        let pos = if i < 0 { i + len as isize } else { i };
        let pos = usize::try_from(pos)
            .ok()
            .filter(|&p| p < len)
            .ok_or(Error::IndexOutOfRange { index: i, len })?;
        at.push(pos);
    }
    at.sort_unstable();
    at.dedup();
    Ok(at)
}

fn sort_slice<T: Sortable>(row: &mut [T], kind: SortKind) {
    match kind {
        SortKind::Quicksort | SortKind::Heapsort => {
            row.sort_unstable_by(|&a, &b| T::numpy_cmp(a, b))
        }
        SortKind::Mergesort | SortKind::Stable => row.sort_by(|&a, &b| T::numpy_cmp(a, b)),
    }
}

fn partition_slice<T: Sortable>(row: &mut [T], positions: &[usize]) {
    if row.len() <= 16 {
        row.sort_unstable_by(|&a, &b| T::numpy_cmp(a, b));
        return;
    }
    let mut from = 0usize;
    for &p in positions {
        if p >= from && from < row.len() {
            row[from..].select_nth_unstable_by(p - from, |&a, &b| T::numpy_cmp(a, b));
            from = p + 1;
        }
    }
}

/// Sorts `a` along `axis` (or flattened when `None`), returning a new array.
pub fn sort(a: &Array, axis: Option<isize>, kind: SortKind) -> Result<Array> {
    if a.dtype().is_opaque() && !a.dtype().is_string() {
        return Err(Error::InvalidValue);
    }
    let (src, ax) = match axis {
        None => (a.flatten(Order::C), 0usize),
        Some(ax) => {
            let resolved = resolve_axis(ax, a.ndim())?;
            (a.copy_with(CopyOrder::K), resolved)
        }
    };
    sort_in_place(&src, ax as isize, kind)?;
    Ok(src)
}

/// Sorts `a` in place along `axis`.
pub fn sort_in_place(a: &Array, axis: isize, kind: SortKind) -> Result<()> {
    if a.dtype().is_string() {
        let ax = resolve_axis(axis, a.ndim())?;
        return a.copy_from(&crate::strings::sort(a, ax)?);
    }
    with_numeric!(a.dtype(), T => {
        a.for_each_row_mut::<T>(axis, |_, row| sort_slice(row, kind))
    })
}

/// Returns indices that sort `a` along `axis`.
pub fn argsort(a: &Array, axis: Option<isize>, kind: SortKind) -> Result<Array> {
    if a.dtype().is_string() {
        let (src, ax) = prep_axis(a, axis)?;
        return crate::strings::argsort(&src, ax);
    }
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let (src, ax) = prep_axis(a, axis)?;
    if src.is_empty() {
        return Array::zeros(INTP, src.shape(), Order::C);
    }
    let mut out = Array::zeros(INTP, src.shape(), Order::C)?;
    let out_es = out.element_strides();
    let ax_stride = out_es[ax] as usize;
    let outer_strides: Vec<usize> = out_es
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != ax)
        .map(|(_, &s)| s as usize)
        .collect();
    let mut pairs_buf = Vec::new();
    with_numeric!(src.dtype(), T => {
        let mut pairs: Vec<(usize, T)> = Vec::new();
        src.for_each_row::<T>(ax as isize, |idx, row| {
            pairs.clear();
            pairs.extend(row.iter().copied().enumerate());
            match kind {
                SortKind::Quicksort | SortKind::Heapsort => {
                    pairs.sort_unstable_by(|&(ia, va), &(ib, vb)| {
                        T::numpy_cmp(va, vb).then_with(|| ia.cmp(&ib))
                    });
                }
                SortKind::Mergesort | SortKind::Stable => {
                    pairs.sort_by(|&(_, va), &(_, vb)| T::numpy_cmp(va, vb));
                }
            }
            let base: usize = idx.iter().zip(&outer_strides).map(|(&c, &s)| c * s).sum();
            pairs_buf.push((base, pairs.iter().map(|&(i, _)| i).collect::<Vec<_>>()));
        })?;
    });
    if INTP == DType::I64 {
        let slice = out.as_mut_slice::<i64>().expect("C-contiguous");
        for (base, idxs) in pairs_buf {
            for (j, pos) in idxs.into_iter().enumerate() {
                slice[base + j * ax_stride] = pos as i64;
            }
        }
    } else {
        let slice = out.as_mut_slice::<i32>().expect("C-contiguous");
        for (base, idxs) in pairs_buf {
            for (j, pos) in idxs.into_iter().enumerate() {
                slice[base + j * ax_stride] = pos as i32;
            }
        }
    }
    Ok(out)
}

/// Partitions `a` at `kth` along `axis`, returning a new array.
pub fn partition(a: &Array, kth: &[isize], axis: Option<isize>) -> Result<Array> {
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let (src, ax) = match axis {
        None => (a.flatten(Order::C), 0usize),
        Some(ax) => {
            let resolved = resolve_axis(ax, a.ndim())?;
            (a.copy_with(CopyOrder::K), resolved)
        }
    };
    partition_in_place(&src, kth, ax as isize)?;
    Ok(src)
}

/// Partitions `a` in place at `kth` along `axis`.
pub fn partition_in_place(a: &Array, kth: &[isize], axis: isize) -> Result<()> {
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let positions = resolve_kth(kth, a.shape()[ax])?;
    with_numeric!(a.dtype(), T => {
        a.for_each_row_mut::<T>(axis, |_, row| partition_slice(row, &positions))
    })
}

/// Returns indices that partition `a` at `kth` along `axis`.
pub fn argpartition(a: &Array, kth: &[isize], axis: Option<isize>) -> Result<Array> {
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let (src, ax) = prep_axis(a, axis)?;
    let positions = resolve_kth(kth, src.shape()[ax])?;
    if src.is_empty() {
        return Array::zeros(INTP, src.shape(), Order::C);
    }
    let mut out = Array::zeros(INTP, src.shape(), Order::C)?;
    let out_es = out.element_strides();
    let ax_stride = out_es[ax] as usize;
    let outer_strides: Vec<usize> = out_es
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != ax)
        .map(|(_, &s)| s as usize)
        .collect();
    let mut rows_out = Vec::new();
    with_numeric!(src.dtype(), T => {
        let mut pairs: Vec<(usize, T)> = Vec::new();
        src.for_each_row::<T>(ax as isize, |idx, row| {
            pairs.clear();
            pairs.extend(row.iter().copied().enumerate());
            if pairs.len() <= 16 {
                pairs.sort_unstable_by(|&(ia, va), &(ib, vb)| {
                    T::numpy_cmp(va, vb).then_with(|| ia.cmp(&ib))
                });
            } else {
                let mut from = 0usize;
                for &p in &positions {
                    if p >= from && from < pairs.len() {
                        pairs[from..].select_nth_unstable_by(p - from, |&(ia, va), &(ib, vb)| {
                            T::numpy_cmp(va, vb).then_with(|| ia.cmp(&ib))
                        });
                        from = p + 1;
                    }
                }
            }
            let base: usize = idx.iter().zip(&outer_strides).map(|(&c, &s)| c * s).sum();
            rows_out.push((base, pairs.iter().map(|&(i, _)| i).collect::<Vec<_>>()));
        })?;
    });
    if INTP == DType::I64 {
        let slice = out.as_mut_slice::<i64>().expect("C-contiguous");
        for (base, idxs) in rows_out {
            for (j, pos) in idxs.into_iter().enumerate() {
                slice[base + j * ax_stride] = pos as i64;
            }
        }
    } else {
        let slice = out.as_mut_slice::<i32>().expect("C-contiguous");
        for (base, idxs) in rows_out {
            for (j, pos) in idxs.into_iter().enumerate() {
                slice[base + j * ax_stride] = pos as i32;
            }
        }
    }
    Ok(out)
}

/// Finds insertion indices in 1-D sorted `a` for each element of `v`.
pub fn searchsorted(a: &Array, v: &Array, side: SearchSide) -> Result<Array> {
    searchsorted_with_sorter(a, v, side, None)
}

/// Finds insertion indices in 1-D `a` (ordered by optional `sorter`) for each element of `v`.
pub fn searchsorted_with_sorter(
    a: &Array,
    v: &Array,
    side: SearchSide,
    sorter: Option<&Array>,
) -> Result<Array> {
    if a.ndim() != 1 || a.dtype().is_opaque() || v.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let ordered_a = match sorter {
        None => a.clone(),
        Some(s) => {
            if s.ndim() != 1 || s.shape() != a.shape() {
                return Err(Error::ShapeMismatch);
            }
            a.take(s, Some(0))?
        }
    };
    let common = promote_types(ordered_a.dtype(), v.dtype())?;
    let a_c = cast_array(&ordered_a, common)?;
    let v_c = cast_array(v, common)?;
    let mut positions = Vec::with_capacity(v_c.len());

    with_numeric!(common, T => {
        let a_vec = a_c.to_vec::<T>().expect("casted to T");
        v_c.for_each_strided::<T>(|x| {
            let pos = match side {
                SearchSide::Left => a_vec.partition_point(|&y| T::numpy_cmp(y, x) == Ordering::Less),
                SearchSide::Right => a_vec.partition_point(|&y| T::numpy_cmp(y, x) != Ordering::Greater),
            };
            positions.push(pos);
        })?;
    });

    if INTP == DType::I64 {
        let data: Vec<i64> = positions.into_iter().map(|p| p as i64).collect();
        Array::from_vec(data, v.shape())
    } else {
        let data: Vec<i32> = positions.into_iter().map(|p| p as i32).collect();
        Array::from_vec(data, v.shape())
    }
}

fn prepare_quantile_layout(
    a: &Array,
    axis: Option<isize>,
    q_shape: &[usize],
    keepdims: bool,
) -> Result<(Array, usize, Vec<usize>, usize)> {
    let (src, ax, reduced_shape) = match axis {
        None => {
            let flat = a.ravel(Order::C)?;
            let rshape = if keepdims {
                vec![1; a.ndim()]
            } else {
                Vec::new()
            };
            (flat, 0usize, rshape)
        }
        Some(raw_ax) => {
            let ax = resolve_axis(raw_ax, a.ndim())?;
            let mut rshape = a.shape().to_vec();
            if keepdims {
                rshape[ax] = 1;
            } else {
                rshape.remove(ax);
            }
            (a.clone(), ax, rshape)
        }
    };
    let mut out_shape = Vec::with_capacity(q_shape.len() + reduced_shape.len());
    out_shape.extend_from_slice(q_shape);
    out_shape.extend_from_slice(&reduced_shape);
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }
    let outer_len: usize = reduced_shape.iter().product();
    Ok((src, ax, out_shape, outer_len))
}

fn eval_quantile_f64(sorted: &[f64], q: f64, method: QuantileMethod) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    if let Some(i) = discrete_index(n, q, method) {
        return sorted[i];
    }
    let v_idx = (n - 1) as f64 * q;
    let lo_f = v_idx.floor();
    let hi_f = v_idx.ceil();
    let lo = (lo_f as usize).min(n - 1);
    let hi = (hi_f as usize).min(n - 1);
    let g = v_idx - lo_f;
    match method {
        QuantileMethod::Linear => {
            let a = sorted[lo];
            let b = sorted[hi];
            if a == b || g == 0.0 {
                a
            } else if g == 1.0 {
                b
            } else if g >= 0.5 {
                b - (b - a) * (1.0 - g)
            } else {
                a + (b - a) * g
            }
        }
        QuantileMethod::Midpoint => 0.5 * (sorted[lo] + sorted[hi]),
        QuantileMethod::Lower | QuantileMethod::Higher | QuantileMethod::Nearest => {
            unreachable!("handled by discrete_index")
        }
    }
}

/// Sorted-row index picked by the discrete methods, which keep the input dtype in NumPy.
fn discrete_index(n: usize, q: f64, method: QuantileMethod) -> Option<usize> {
    let v_idx = (n - 1) as f64 * q;
    let i = match method {
        QuantileMethod::Lower => v_idx.floor(),
        QuantileMethod::Higher => v_idx.ceil(),
        QuantileMethod::Nearest => v_idx.round_ties_even(),
        _ => return None,
    };
    Some((i as usize).min(n - 1))
}

/// Computes the median along `axis` (or flattened when `None`).
pub fn median(a: &Array, axis: Option<isize>, keepdims: bool) -> Result<Array> {
    if a.dtype().is_complex() || a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let (src, ax, out_shape, _outer_len) = prepare_quantile_layout(a, axis, &[], keepdims)?;
    let n = src.shape()[ax];
    if n == 0 {
        return Err(Error::Empty);
    }
    let out_dtype = if a.dtype() == DType::F32 {
        DType::F32
    } else {
        DType::F64
    };
    let mut vals = Vec::with_capacity(out_shape.iter().product());
    let lo = (n - 1) / 2;
    let hi = n / 2;
    let mut work: Vec<f64> = Vec::with_capacity(n);

    macro_rules! run_median {
        ($($d:ident $t:ty),*) => {
            match src.dtype() {
                $(DType::$d => {
                    src.for_each_row::<$t>(ax as isize, |_, row| {
                        if row.iter().any(|x| x.is_nan_val()) {
                            vals.push(f64::NAN);
                            return;
                        }
                        work.clear();
                        work.extend(row.iter().map(|x| x.to_f64_lossy()));
                        work.select_nth_unstable_by(lo, |&x, &y| cmp_f64(x, y));
                        let a_val = work[lo];
                        let m = if lo == hi {
                            a_val
                        } else {
                            let (_, right) = work.split_at_mut(lo + 1);
                            let b_val = *right.iter().min_by(|&&x, &&y| cmp_f64(x, y)).expect("hi > lo");
                            0.5 * (a_val + b_val)
                        };
                        vals.push(m);
                    })?;
                })*
                _ => return Err(Error::InvalidValue),
            }
        };
    }
    run_median!(
        Bool RawBool, I8 i8, U8 u8, I16 i16, U16 u16, I32 i32, U32 u32, I64 i64, U64 u64, F32 f32,
        F64 f64
    );

    if out_dtype == DType::F32 {
        let f32s: Vec<f32> = vals.into_iter().map(|v| v as f32).collect();
        Array::from_vec(f32s, &out_shape)
    } else {
        Array::from_vec(vals, &out_shape)
    }
}

fn quantiles_impl(
    a: &Array,
    q: &Array,
    percent: bool,
    axis: Option<isize>,
    method: QuantileMethod,
    keepdims: bool,
) -> Result<Array> {
    if a.dtype() == DType::Bool
        || a.dtype().is_complex()
        || a.dtype().is_opaque()
        || q.dtype().is_complex()
        || q.dtype().is_opaque()
    {
        return Err(Error::InvalidValue);
    }
    let q_f64 = cast_array(q, DType::F64)?;
    let mut qs = Vec::with_capacity(q_f64.len());
    let mut q_err = false;
    q_f64.for_each_strided::<f64>(|raw| {
        let norm = if percent { raw / 100.0 } else { raw };
        if !(0.0..=1.0).contains(&norm) {
            q_err = true;
        }
        qs.push(norm);
    })?;
    if q_err || qs.is_empty() {
        return Err(Error::InvalidValue);
    }

    let (src, ax, out_shape, outer_len) = prepare_quantile_layout(a, axis, q.shape(), keepdims)?;
    let n = src.shape()[ax];
    if n == 0 {
        return Err(Error::Empty);
    }
    if discrete_index(1, 0.0, method).is_some() {
        // Pick from the typed row so integers keep their dtype and full 64-bit precision.
        return with_numeric!(src.dtype(), T => {
            let mut rows: Vec<T> = Vec::with_capacity(qs.len() * outer_len);
            let mut work: Vec<T> = Vec::with_capacity(n);
            src.for_each_row::<T>(ax as isize, |_, row| {
                work.clear();
                work.extend_from_slice(row);
                work.sort_unstable_by(|&x, &y| T::numpy_cmp(x, y));
                // NaN sorts last, so a NaN row yields NaN like NumPy.
                let nan = work[n - 1].is_nan_val();
                rows.extend(qs.iter().map(|&q| {
                    if nan { work[n - 1] } else { work[discrete_index(n, q, method).expect("discrete")] }
                }));
            })?;
            let q_len = qs.len();
            let out: Vec<T> = (0..q_len * outer_len)
                .map(|k| rows[(k % outer_len) * q_len + k / outer_len])
                .collect();
            Array::from_vec(out, &out_shape)
        });
    }
    let out_dtype = if a.dtype() == DType::F32 {
        DType::F32
    } else {
        DType::F64
    };
    let q_len = qs.len();
    let mut out_buf = vec![0.0f64; q_len * outer_len];
    let mut row_pos = 0usize;
    let mut work: Vec<f64> = Vec::with_capacity(n);

    macro_rules! run_q {
        ($($d:ident $t:ty),*) => {
            match src.dtype() {
                $(DType::$d => {
                    src.for_each_row::<$t>(ax as isize, |_, row| {
                        if row.iter().any(|x| x.is_nan_val()) {
                            for qi in 0..q_len {
                                out_buf[qi * outer_len + row_pos] = f64::NAN;
                            }
                            row_pos += 1;
                            return;
                        }
                        work.clear();
                        work.extend(row.iter().map(|x| x.to_f64_lossy()));
                        work.sort_unstable_by(|&x, &y| cmp_f64(x, y));
                        for (qi, &q_val) in qs.iter().enumerate() {
                            out_buf[qi * outer_len + row_pos] = eval_quantile_f64(&work, q_val, method);
                        }
                        row_pos += 1;
                    })?;
                })*
                _ => return Err(Error::InvalidValue),
            }
        };
    }
    run_q!(
        I8 i8, U8 u8, I16 i16, U16 u16, I32 i32, U32 u32, I64 i64, U64 u64, F32 f32, F64 f64
    );

    if out_dtype == DType::F32 {
        let f32s: Vec<f32> = out_buf.into_iter().map(|v| v as f32).collect();
        Array::from_vec(f32s, &out_shape)
    } else {
        Array::from_vec(out_buf, &out_shape)
    }
}

/// Computes `q`-th percentiles (`0..=100`) along `axis` (or flattened when `None`).
pub fn percentile(
    a: &Array,
    q: &Array,
    axis: Option<isize>,
    method: QuantileMethod,
    keepdims: bool,
) -> Result<Array> {
    quantiles_impl(a, q, true, axis, method, keepdims)
}

/// Computes `q`-th quantiles (`0..=1`) along `axis` (or flattened when `None`).
pub fn quantile(
    a: &Array,
    q: &Array,
    axis: Option<isize>,
    method: QuantileMethod,
    keepdims: bool,
) -> Result<Array> {
    quantiles_impl(a, q, false, axis, method, keepdims)
}

pub(crate) fn intp_array(vals: Vec<usize>, shape: &[usize]) -> Result<Array> {
    if INTP == DType::I64 {
        let v: Vec<i64> = vals.into_iter().map(|x| x as i64).collect();
        Array::from_vec(v, shape)
    } else {
        let v: Vec<i32> = vals.into_iter().map(|x| x as i32).collect();
        Array::from_vec(v, shape)
    }
}

/// Finds sorted unique elements (and optionally first-occurrence indices, inverse, and counts)
/// of flattened `a`.
pub fn unique(
    a: &Array,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
) -> Result<UniqueResult> {
    if a.dtype().is_string() {
        return crate::strings::unique(a, return_index, return_inverse, return_counts);
    }
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let orig_shape = a.shape().to_vec();
    let flat = a.ravel(Order::C)?;
    let n = flat.len();

    let mut indices_v = Vec::new();
    let mut inverse_v = if return_inverse {
        vec![0usize; n]
    } else {
        Vec::new()
    };
    let mut counts_v = Vec::new();
    let values: Array;

    with_numeric!(flat.dtype(), T => {
        let data = flat.to_vec::<T>().expect("ravel matches dtype");
        let mut pairs: Vec<(usize, T)> = data.into_iter().enumerate().collect();
        pairs.sort_by(|&(ia, va), &(ib, vb)| T::numpy_cmp(va, vb).then_with(|| ia.cmp(&ib)));

        let mut values_v: Vec<T> = Vec::new();
        let mut last: Option<T> = None;
        for (idx, val) in pairs {
            let is_new = match last {
                None => true,
                // NumPy's equal_nan: every NaN (complex: either part) collapses into one entry.
                Some(prev) => {
                    T::numpy_cmp(prev, val) != Ordering::Equal
                        && !(prev.is_nan_val() && val.is_nan_val())
                }
            };
            if is_new {
                last = Some(val);
                values_v.push(val);
                if return_index {
                    indices_v.push(idx);
                }
                if return_counts {
                    counts_v.push(1);
                }
            } else if return_counts {
                *counts_v.last_mut().expect("non-empty") += 1;
            }
            if return_inverse {
                inverse_v[idx] = values_v.len() - 1;
            }
        }
        let vlen = values_v.len();
        values = Array::from_vec(values_v, &[vlen])?;
    });

    let vlen = values.len();
    let indices = return_index
        .then(|| intp_array(indices_v, &[vlen]))
        .transpose()?;
    let inverse = return_inverse
        .then(|| intp_array(inverse_v, &orig_shape))
        .transpose()?;
    let counts = return_counts
        .then(|| intp_array(counts_v, &[vlen]))
        .transpose()?;

    Ok(UniqueResult {
        values,
        indices,
        inverse,
        counts,
    })
}

impl Array {
    /// Returns a sorted copy along `axis` (or flattened when `None`).
    pub fn sort(&self, axis: Option<isize>, kind: SortKind) -> Result<Array> {
        sort(self, axis, kind)
    }

    /// Sorts `self` in place along `axis`.
    pub fn sort_in_place(&self, axis: isize, kind: SortKind) -> Result<()> {
        sort_in_place(self, axis, kind)
    }

    /// Returns indices that sort `self` along `axis`.
    pub fn argsort(&self, axis: Option<isize>, kind: SortKind) -> Result<Array> {
        argsort(self, axis, kind)
    }

    /// Returns a partitioned copy at `kth` along `axis`.
    pub fn partition(&self, kth: &[isize], axis: Option<isize>) -> Result<Array> {
        partition(self, kth, axis)
    }

    /// Partitions `self` in place at `kth` along `axis`.
    pub fn partition_in_place(&self, kth: &[isize], axis: isize) -> Result<()> {
        partition_in_place(self, kth, axis)
    }

    /// Returns indices that partition `self` at `kth` along `axis`.
    pub fn argpartition(&self, kth: &[isize], axis: Option<isize>) -> Result<Array> {
        argpartition(self, kth, axis)
    }

    /// Finds insertion indices in 1-D sorted `self` for each element of `v`.
    pub fn searchsorted(&self, v: &Array, side: SearchSide) -> Result<Array> {
        searchsorted(self, v, side)
    }

    /// Computes the median along `axis` (or flattened when `None`).
    pub fn median(&self, axis: Option<isize>, keepdims: bool) -> Result<Array> {
        median(self, axis, keepdims)
    }

    /// Computes percentiles along `axis` (or flattened when `None`).
    pub fn percentile(
        &self,
        q: &Array,
        axis: Option<isize>,
        method: QuantileMethod,
        keepdims: bool,
    ) -> Result<Array> {
        percentile(self, q, axis, method, keepdims)
    }

    /// Computes quantiles along `axis` (or flattened when `None`).
    pub fn quantile(
        &self,
        q: &Array,
        axis: Option<isize>,
        method: QuantileMethod,
        keepdims: bool,
    ) -> Result<Array> {
        quantile(self, q, axis, method, keepdims)
    }

    /// Finds sorted unique elements of flattened `self`.
    pub fn unique(
        &self,
        return_index: bool,
        return_inverse: bool,
        return_counts: bool,
    ) -> Result<UniqueResult> {
        unique(self, return_index, return_inverse, return_counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scalar;

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> Array {
        Array::from_vec(v, shape).unwrap()
    }

    #[test]
    fn sort_all_dtypes_and_complex_with_nans() {
        // Bool
        let b = arr(vec![RawBool(1), RawBool(0), RawBool(1), RawBool(0)], &[4]);
        assert!(
            sort(&b, Some(0), SortKind::Quicksort)
                .unwrap()
                .to_vec::<RawBool>()
                .unwrap()
                == [RawBool(0), RawBool(0), RawBool(1), RawBool(1)]
        );

        // Signed / unsigned integers
        let u = arr(vec![30u8, 10, 20], &[3]);
        assert_eq!(
            sort(&u, Some(0), SortKind::Heapsort)
                .unwrap()
                .to_vec::<u8>()
                .unwrap(),
            [10, 20, 30]
        );
        let i = arr(vec![-5i16, 100, -20], &[3]);
        assert_eq!(
            sort(&i, Some(0), SortKind::Mergesort)
                .unwrap()
                .to_vec::<i16>()
                .unwrap(),
            [-20, -5, 100]
        );
        assert_eq!(
            sort(&arr(vec![3i8, -1, 2], &[3]), None, SortKind::Quicksort)
                .unwrap()
                .to_vec::<i8>()
                .unwrap(),
            [-1, 2, 3]
        );
        assert_eq!(
            sort(&arr(vec![3u16, 1, 2], &[3]), None, SortKind::Quicksort)
                .unwrap()
                .to_vec::<u16>()
                .unwrap(),
            [1, 2, 3]
        );
        assert_eq!(
            sort(&arr(vec![3i32, -1, 2], &[3]), None, SortKind::Quicksort)
                .unwrap()
                .to_vec::<i32>()
                .unwrap(),
            [-1, 2, 3]
        );
        assert_eq!(
            sort(&arr(vec![3u32, 1, 2], &[3]), None, SortKind::Quicksort)
                .unwrap()
                .to_vec::<u32>()
                .unwrap(),
            [1, 2, 3]
        );
        assert_eq!(
            sort(&arr(vec![3i64, -1, 2], &[3]), None, SortKind::Quicksort)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            [-1, 2, 3]
        );
        assert_eq!(
            sort(&arr(vec![3u64, 1, 2], &[3]), None, SortKind::Quicksort)
                .unwrap()
                .to_vec::<u64>()
                .unwrap(),
            [1, 2, 3]
        );
        assert_eq!(
            sort(&arr(vec![3.0f32, -1.0, 2.0], &[3]), None, SortKind::Stable)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [-1.0, 2.0, 3.0]
        );

        // F32 / F64 with NaN and -0.0
        let f = arr(
            vec![f64::NAN, 3.0, -0.0, 1.0, f64::NEG_INFINITY, f64::NAN],
            &[6],
        );
        let sf = sort(&f, Some(0), SortKind::Stable).unwrap();
        let v = sf.to_vec::<f64>().unwrap();
        assert_eq!(v[0], f64::NEG_INFINITY);
        assert_eq!(v[1], 0.0);
        assert_eq!(v[2], 1.0);
        assert_eq!(v[3], 3.0);
        assert!(v[4].is_nan() && v[5].is_nan());

        // C64 & C128 total order with NaNs
        let c = arr(
            vec![
                Complex::new(2.0f64, 1.0),
                Complex::new(f64::NAN, 1.0),
                Complex::new(1.0, 5.0),
                Complex::new(1.0, -2.0),
                Complex::new(1.0, f64::NAN),
                Complex::new(f64::NAN, f64::NAN),
            ],
            &[6],
        );
        let sc = sort(&c, Some(0), SortKind::Stable).unwrap();
        let cv = sc.to_vec::<Complex<f64>>().unwrap();
        assert_eq!(cv[0], Complex::new(1.0, -2.0));
        assert_eq!(cv[1], Complex::new(1.0, 5.0));
        assert_eq!(cv[2], Complex::new(2.0, 1.0));
        assert!(cv[3].is_nan() && cv[4].is_nan() && cv[5].is_nan());
        // NumPy order: R+nanj < nan+Rj < nan+nanj
        assert!(cv[3].re == 1.0 && cv[3].im.is_nan());
        assert!(cv[4].re.is_nan() && cv[4].im == 1.0);
        assert!(cv[5].re.is_nan() && cv[5].im.is_nan());

        let c32 = arr(
            vec![Complex::new(1.0f32, 2.0), Complex::new(1.0, -1.0)],
            &[2],
        );
        assert_eq!(
            sort(&c32, Some(0), SortKind::Quicksort)
                .unwrap()
                .to_vec::<Complex<f32>>()
                .unwrap(),
            [Complex::new(1.0, -1.0), Complex::new(1.0, 2.0)]
        );
    }

    #[test]
    fn non_contiguous_argsort_stability_and_64d() {
        let a = arr(vec![3i32, 1, 2, 9, 7, 8], &[2, 3]);
        // Non-contiguous sort along axis 0
        let s0 = sort(&a, Some(0), SortKind::Quicksort).unwrap();
        assert_eq!(s0.to_vec::<i32>().unwrap(), [3, 1, 2, 9, 7, 8]);
        let flipped = a.slice(0, 1, -1, 2).unwrap();
        let sf = sort(&flipped, Some(0), SortKind::Quicksort).unwrap();
        assert_eq!(sf.to_vec::<i32>().unwrap(), [3, 1, 2, 9, 7, 8]);

        // Argsort stability
        let dup = arr(vec![2i32, 1, 2, 1, 2], &[5]);
        assert_eq!(
            argsort(&dup, Some(0), SortKind::Stable)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            [1, 3, 0, 2, 4]
        );
        let fdup = arr(vec![0.0f64, -0.0, f64::NAN, f64::NAN, -1.0], &[5]);
        assert_eq!(
            argsort(&fdup, Some(0), SortKind::Mergesort)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            [4, 0, 1, 2, 3]
        );

        // Read-only error on sort_in_place
        let mut ro = arr(vec![3i32, 1, 2], &[3]);
        ro.set_read_only();
        assert_eq!(
            sort_in_place(&ro, 0, SortKind::Quicksort).unwrap_err(),
            Error::ReadOnly
        );

        // 64D sort along axis -1
        let mut s64 = [1usize; MAX_NDIM];
        s64[0] = 2;
        s64[63] = 3;
        let a64 = Array::from_vec(vec![3i32, 1, 2, 6, 4, 5], &s64).unwrap();
        let r64 = sort(&a64, Some(-1), SortKind::Quicksort).unwrap();
        assert_eq!(r64.to_vec::<i32>().unwrap(), [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn partition_searchsorted_median_quantile_and_unique() {
        let p = partition(&arr(vec![5i32, 1, 4, 2, 3], &[5]), &[2], Some(0)).unwrap();
        let pv = p.to_vec::<i32>().unwrap();
        assert_eq!(pv[2], 3);
        assert!(pv[..2].iter().all(|&x| x <= 3));
        assert!(pv[3..].iter().all(|&x| x >= 3));

        let ip = arr(vec![5i32, 1, 4, 2, 3], &[5]);
        partition_in_place(&ip, &[1, 3], 0).unwrap();
        let ipv = ip.to_vec::<i32>().unwrap();
        assert_eq!(ipv[1], 2);
        assert_eq!(ipv[3], 4);

        let ap = argpartition(&arr(vec![5i32, 1, 4, 2, 3], &[5]), &[2], Some(0)).unwrap();
        assert_eq!(ap.to_vec::<i64>().unwrap()[2], 4);

        // searchsorted
        let sorted = arr(vec![10i32, 20, 20, 30], &[4]);
        let queries = arr(vec![20i32, 25], &[2]);
        assert_eq!(
            searchsorted(&sorted, &queries, SearchSide::Left)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            [1, 3]
        );
        assert_eq!(
            searchsorted(&sorted, &queries, SearchSide::Right)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            [3, 3]
        );
        let q0 = Array::from_scalar(Scalar::F64(20.0)).unwrap();
        let s0 = searchsorted(&sorted, &q0, SearchSide::Right).unwrap();
        assert_eq!(s0.shape(), &[]);
        assert_eq!(s0.get_scalar(&[]).unwrap(), Scalar::I64(3));

        // median / percentile / quantile
        let m_data = arr(vec![7i32, 1, 3, 2, 10, 20, 30, 40], &[2, 4]);
        let med = median(&m_data, Some(1), true).unwrap();
        assert_eq!(med.shape(), &[2, 1]);
        assert_eq!(med.to_vec::<f64>().unwrap(), [2.5, 25.0]);

        let q_vals = arr(vec![0.25f64, 0.75], &[2]);
        let qu = quantile(&m_data, &q_vals, Some(1), QuantileMethod::Linear, false).unwrap();
        assert_eq!(qu.shape(), &[2, 2]);
        assert_eq!(qu.to_vec::<f64>().unwrap(), [1.75, 17.5, 4.0, 32.5]);

        let pct = percentile(
            &arr(vec![10.0f64, 20.0, 30.0, 40.0], &[4]),
            &Array::from_scalar(Scalar::F64(50.0)).unwrap(),
            None,
            QuantileMethod::Midpoint,
            false,
        )
        .unwrap();
        assert_eq!(pct.get_scalar(&[]).unwrap(), Scalar::F64(25.0));

        let q_single = Array::from_scalar(Scalar::F64(0.4)).unwrap();
        let q_base = arr(vec![10.0f64, 20.0, 30.0, 40.0], &[4]);
        assert_eq!(
            quantile(&q_base, &q_single, None, QuantileMethod::Lower, false)
                .unwrap()
                .get_scalar(&[])
                .unwrap(),
            Scalar::F64(20.0)
        );
        assert_eq!(
            quantile(&q_base, &q_single, None, QuantileMethod::Higher, false)
                .unwrap()
                .get_scalar(&[])
                .unwrap(),
            Scalar::F64(30.0)
        );
        assert_eq!(
            quantile(&q_base, &q_single, None, QuantileMethod::Nearest, false)
                .unwrap()
                .get_scalar(&[])
                .unwrap(),
            Scalar::F64(20.0)
        );

        // NaN propagation in median/quantile
        let nan_arr = arr(vec![1.0f64, f64::NAN, 3.0], &[3]);
        assert!(
            median(&nan_arr, None, false)
                .unwrap()
                .to_vec::<f64>()
                .unwrap()[0]
                .is_nan()
        );

        // unique including C128
        let u = unique(&arr(vec![5i32, 2, 5, 2], &[2, 2]), true, true, true).unwrap();
        assert_eq!(u.values.to_vec::<i32>().unwrap(), [2, 5]);
        assert_eq!(u.indices.unwrap().to_vec::<i64>().unwrap(), [1, 0]);
        assert_eq!(u.inverse.as_ref().unwrap().shape(), &[2, 2]);
        assert_eq!(u.inverse.unwrap().to_vec::<i64>().unwrap(), [1, 0, 1, 0]);
        assert_eq!(u.counts.unwrap().to_vec::<i64>().unwrap(), [2, 2]);

        let uc = unique(
            &arr(
                vec![
                    Complex::new(2.0f64, 0.0),
                    Complex::new(1.0, 1.0),
                    Complex::new(2.0, 0.0),
                    Complex::new(f64::NAN, 1.0),
                    Complex::new(1.0, f64::NAN),
                ],
                &[5],
            ),
            true,
            false,
            true,
        )
        .unwrap();
        assert_eq!(uc.values.len(), 3);
        assert_eq!(uc.indices.unwrap().to_vec::<i64>().unwrap(), [1, 0, 4]);
        assert_eq!(uc.counts.unwrap().to_vec::<i64>().unwrap(), [1, 2, 2]);
    }
}
