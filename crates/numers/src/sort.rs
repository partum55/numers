//! Sorting, partitioning, searching, quantiles, and unique elements on [`Array`].

#![forbid(unsafe_code)]

use std::cmp::Ordering;

use crate::array::Array;
use crate::array::ArrayMut;
use crate::datetime::NAT;
use crate::dtype::{DType, INTP, Item, promote_types};
use crate::err_state::{FpFlags, report};
use crate::error::{Error, Result};
use crate::float128_fn;
use crate::kernels::complex::{Complex, cmp_complex};
use crate::kernels::element::RawBool;
use crate::kernels::quick;
use crate::kernels::radix;
use crate::layout::{CopyOrder, Order, normalize_axes, resolve_axis};
use crate::scalar::Scalar;
use crate::shape::cast_array;
use crate::ufunc::through_native;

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

/// Method of [`percentile`] and [`quantile`]: NumPy's nine from Hyndman and Fan (1996), and four
/// variants of `Linear` that do not interpolate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuantileMethod {
    #[default]
    Linear,
    Lower,
    Higher,
    Midpoint,
    Nearest,
    InvertedCdf,
    AveragedInvertedCdf,
    ClosestObservation,
    InterpolatedInvertedCdf,
    Hazen,
    Weibull,
    MedianUnbiased,
    NormalUnbiased,
}

impl QuantileMethod {
    /// NumPy's name of every method, in its order.
    pub const ALL: [(&'static str, QuantileMethod); 13] = [
        ("inverted_cdf", QuantileMethod::InvertedCdf),
        ("averaged_inverted_cdf", QuantileMethod::AveragedInvertedCdf),
        ("closest_observation", QuantileMethod::ClosestObservation),
        (
            "interpolated_inverted_cdf",
            QuantileMethod::InterpolatedInvertedCdf,
        ),
        ("hazen", QuantileMethod::Hazen),
        ("weibull", QuantileMethod::Weibull),
        ("linear", QuantileMethod::Linear),
        ("median_unbiased", QuantileMethod::MedianUnbiased),
        ("normal_unbiased", QuantileMethod::NormalUnbiased),
        ("lower", QuantileMethod::Lower),
        ("higher", QuantileMethod::Higher),
        ("midpoint", QuantileMethod::Midpoint),
        ("nearest", QuantileMethod::Nearest),
    ];

    /// The method that NumPy calls `name`.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.iter().find(|m| m.0 == name).map(|m| m.1)
    }

    /// Whether the result is always an element of the input, and so keeps its dtype.
    pub fn is_discrete(self) -> bool {
        use QuantileMethod::*;
        matches!(
            self,
            Lower | Higher | Nearest | InvertedCdf | ClosestObservation
        )
    }
}

/// Options of [`quantile_with`].
#[derive(Clone, Copy, Debug, Default)]
pub struct QuantileOptions<'a> {
    pub method: QuantileMethod,
    /// `q` counts to 100, not to 1.
    pub percent: bool,
    pub keepdims: bool,
    /// Leave NaNs out (`nanquantile`); otherwise a NaN makes its quantiles NaN.
    pub ignore_nan: bool,
    /// Weights in the shape of `a`, or of its reduced axes; only for `InvertedCdf`.
    pub weights: Option<&'a Array>,
    /// `q` was a plain number, whose precision does not widen the result (NEP 50).
    pub weak_q: bool,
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
    /// The order of `sort(descending=True)`: values reversed, but NaNs still last.
    #[inline]
    fn numpy_cmp_desc(a: Self, b: Self) -> Ordering {
        let nan = a.nan_rank().cmp(&b.nan_rank());
        nan.then_with(|| Self::numpy_cmp(b, a))
    }
    fn is_nan_val(self) -> bool {
        false
    }
    /// 0 without a NaN; a higher rank sorts later whatever the values are.
    fn nan_rank(self) -> u8 {
        u8::from(self.is_nan_val())
    }
    fn to_f64_lossy(self) -> f64 {
        0.0
    }
    /// Sorts `row` with the radix kernel, as `numpy_cmp`, or as `numpy_cmp_desc` when `desc`;
    /// stably when `stable`. False, with `row` as it was, for a type without a key.
    fn radix_sort(_row: &mut [Self], _desc: bool, _stable: bool) -> bool {
        false
    }
    /// The positions that sort `row` as [`Sortable::radix_sort`] does, into `out`. False for a
    /// type without a key.
    fn radix_argsort<O: radix::Index>(_row: &[Self], _desc: bool, _out: &mut [O]) -> bool {
        false
    }
    /// Sorts `row` as `numpy_cmp`, stably when `stable`, with the vectorized quicksort. False, with
    /// `row` as it was, where another sort is better or it cannot run.
    fn quick_sort(_row: &mut [Self], _stable: bool) -> bool {
        false
    }
    /// Puts the elements of `row` at the ascending `positions` where a sort does, and all others
    /// on their side of them, as [`Sortable::quick_sort`].
    fn quick_select(_row: &mut [Self], _positions: &[usize]) -> bool {
        false
    }
    /// The positions of the elements of `row` before `middle` in the order of `numpy_cmp`, then of
    /// those equal to it and of those after it, each in order.
    fn sides(row: &[Self], middle: Self) -> Vec<usize> {
        // By the bits of -1, 0 and 1: before at 3, equal at 0, after at 1.
        let side = |x: Self| Self::numpy_cmp(x, middle) as i8 as usize & 3;
        let mut counts = [0usize; 4];
        for &x in row {
            counts[side(x)] += 1;
        }
        let mut at = [counts[3], counts[3] + counts[0], 0, 0];
        let mut out = vec![0; row.len()];
        for (i, &x) in row.iter().enumerate() {
            let next = &mut at[side(x)];
            out[*next] = i;
            *next += 1;
        }
        out
    }
    /// The radix key of `self` as a `u64`, ordering as `numpy_cmp`; `None` for a type without
    /// one.
    #[inline]
    fn key_u64(self) -> Option<u64> {
        None
    }
}

/// The least length that the vectorized quicksort takes: below, there is nothing to vectorize.
const QUICK: usize = 9;

/// Lengths of integers that the radix sort takes sooner: few of their bits differ, and all fits in
/// the cache.
const RADIX_INTS: std::ops::Range<usize> = 1 << 11..1 << 15;

/// The radix sorts of a type, by an unsigned key that orders as `numpy_cmp` and one that orders
/// as `numpy_cmp_desc`.
macro_rules! radix_by {
    ($key:expr, $desc:expr) => {
        #[inline]
        fn key_u64(self) -> Option<u64> {
            Some(($key)(self) as u64)
        }
        fn radix_sort(row: &mut [Self], desc: bool, stable: bool) -> bool {
            if desc {
                radix::sort(row, $desc, stable)
            } else {
                radix::sort(row, $key, stable)
            }
            true
        }
        fn radix_argsort<O: radix::Index>(row: &[Self], desc: bool, out: &mut [O]) -> bool {
            if desc {
                radix::argsort(row, $desc, out)
            } else {
                radix::argsort(row, $key, out)
            }
            true
        }
    };
}

/// The radix sorts of a float type `$u` the size of its bits, by the keys `$key` and `$desc` of
/// [`float_keys`].
macro_rules! radix_float {
    ($u:ty, $key:ident, $desc:ident) => {
        #[inline]
        fn key_u64(self) -> Option<u64> {
            Some($key(self.to_bits()) as u64)
        }
        fn radix_sort(row: &mut [Self], desc: bool, stable: bool) -> bool {
            if desc {
                radix::sort(row, |v: Self| $desc(v.to_bits()), stable);
            } else if stable {
                radix::sort(row, |v: Self| $key(v.to_bits()), true);
            } else {
                // The bits themselves, in a one-to-one map that keeps the order of numbers: every
                // NaN and zero stays as it was. NaNs with the sign bit come first, and go last.
                const TOP: u32 = <$u>::BITS - 1;
                let flip = |b: $u| b ^ ((b >> TOP).wrapping_neg() | 1 << TOP);
                let unflip = |b: $u| b ^ (((b >> TOP) ^ 1).wrapping_neg() | 1 << TOP);
                for v in row.iter_mut() {
                    *v = Self::from_bits(flip(v.to_bits()));
                }
                radix::sort(row, |v: Self| v.to_bits(), false);
                for v in row.iter_mut() {
                    *v = Self::from_bits(unflip(v.to_bits()));
                }
                let nans = row.iter().take_while(|v| v.is_nan()).count();
                row.rotate_left(nans);
            }
            true
        }
        fn radix_argsort<O: radix::Index>(row: &[Self], desc: bool, out: &mut [O]) -> bool {
            if desc {
                radix::argsort(row, |v: Self| $desc(v.to_bits()), out)
            } else {
                radix::argsort(row, |v: Self| $key(v.to_bits()), out)
            }
            true
        }
    };
}

/// Radix keys of floats from their bits: NaNs last and all equal, -0.0 equal to 0.0.
macro_rules! float_keys {
    ($($name:ident, $desc:ident: $u:ty, $inf:expr;)*) => {$(
        #[inline(always)]
        fn $name(bits: $u) -> $u {
            const SIGN: $u = 1 << (<$u>::BITS - 1);
            let abs = bits & !SIGN;
            if abs > $inf {
                return <$u>::MAX;
            }
            let bits = if abs == 0 { 0 } else { bits };
            if bits & SIGN != 0 { !bits } else { bits | SIGN }
        }
        /// Never `MAX` but for a NaN, as the key of a number is never 0.
        #[inline(always)]
        fn $desc(bits: $u) -> $u {
            let k = $name(bits);
            if k == <$u>::MAX { k } else { !k }
        }
    )*};
}
float_keys! {
    key_f16, key_f16_desc: u16, 0x7c00;
    key_f32, key_f32_desc: u32, 0x7f80_0000;
    key_f64, key_f64_desc: u64, 0x7ff0_0000_0000_0000;
}

impl Sortable for RawBool {
    #[inline]
    fn numpy_cmp(a: Self, b: Self) -> Ordering {
        cmp_bool(a, b)
    }
    fn to_f64_lossy(self) -> f64 {
        f64::from(bool::from(self))
    }
    radix_by!(|v: RawBool| u8::from(v.0 != 0), |v: RawBool| u8::from(
        v.0 == 0
    ));
}

macro_rules! impl_sortable_ord {
    ($($t:ty => $u:ty $({$($more:item)*})?),*) => {$(
        impl Sortable for $t {
            $($($more)*)?
            #[inline]
            fn numpy_cmp(a: Self, b: Self) -> Ordering {
                a.cmp(&b)
            }
            fn to_f64_lossy(self) -> f64 {
                self as f64
            }
            // The sign bit flipped: the order of signed integers as unsigned ones.
            radix_by!(
                |v: $t| (v as $u) ^ (<$t>::MIN as $u),
                |v: $t| !((v as $u) ^ (<$t>::MIN as $u))
            );
        }
    )*};
}
impl_sortable_ord!(i8 => u8, u8 => u8, i16 => u16, u16 => u16, i32 => u32, u32 => u32, u64 => u64,
i64 => u64 {
    fn quick_sort(row: &mut [Self], _stable: bool) -> bool {
        let quick = row.len() >= QUICK && !RADIX_INTS.contains(&row.len()) && quick::available();
        if quick {
            quick::sort(row);
        }
        quick
    }
    fn quick_select(row: &mut [Self], positions: &[usize]) -> bool {
        let quick = row.len() >= QUICK && quick::available();
        if quick {
            quick::select(row, positions);
        }
        quick
    }
    fn sides(row: &[Self], middle: Self) -> Vec<usize> {
        quick::sides(row, middle)
    }
});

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
    radix_float!(u16, key_f16, key_f16_desc);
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
    radix_float!(u32, key_f32, key_f32_desc);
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
    radix_float!(u64, key_f64, key_f64_desc);
    fn quick_sort(row: &mut [Self], stable: bool) -> bool {
        row.len() >= QUICK && quick::available() && quick::sort_floats(row, stable)
    }
    fn quick_select(row: &mut [Self], positions: &[usize]) -> bool {
        row.len() >= QUICK && quick::available() && quick::select_floats(row, positions)
    }
    fn sides(row: &[Self], middle: Self) -> Vec<usize> {
        quick::sides(row, middle)
    }
}

impl Sortable for Complex<f32> {
    fn nan_rank(self) -> u8 {
        2 * u8::from(self.re.is_nan()) + u8::from(self.im.is_nan())
    }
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
    fn nan_rank(self) -> u8 {
        2 * u8::from(self.re.is_nan()) + u8::from(self.im.is_nan())
    }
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
            d @ crate::dtype::not_numeric!() => {
                return Err(Error::NotYet {
                    op: "sort",
                    dtype: d,
                })
            }
        }
    };
}

fn prep_axis(a: &Array, axis: Option<isize>) -> Result<(Array, usize)> {
    match axis {
        None | Some(0 | -1) if a.ndim() == 0 => Ok((a.ravel(Order::C)?, 0)),
        None => Ok((a.ravel(Order::C)?, 0)),
        Some(0 | -1) if a.ndim() == 0 => Ok((a.ravel(Order::C)?, 0)),
        Some(ax) => Ok((a.clone(), resolve_axis(ax, a.ndim())?)),
    }
}

/// The positions `kth` of an axis of `len`; an array without elements takes any.
fn resolve_kth(kth: &[isize], len: usize, empty: bool) -> Result<Vec<usize>> {
    if empty {
        return Ok(Vec::new());
    }
    let mut at = Vec::with_capacity(kth.len());
    for &i in kth {
        let pos = if i < 0 { i + len as isize } else { i };
        let pos = usize::try_from(pos)
            .ok()
            .filter(|&p| p < len)
            .ok_or_else(|| Error::Value(format!("kth(={pos}) out of bounds ({len})")))?;
        at.push(pos);
    }
    at.sort_unstable();
    at.dedup();
    Ok(at)
}

fn sort_slice<T: Sortable>(row: &mut [T], kind: SortKind, desc: bool) {
    let stable = matches!(kind, SortKind::Mergesort | SortKind::Stable);
    if !desc && T::quick_sort(row, stable) {
        return;
    }
    if T::radix_sort(row, desc, stable) {
        return;
    }
    let cmp = if desc {
        T::numpy_cmp_desc
    } else {
        T::numpy_cmp
    };
    match kind {
        SortKind::Quicksort | SortKind::Heapsort => row.sort_unstable_by(|&a, &b| cmp(a, b)),
        SortKind::Mergesort | SortKind::Stable => row.sort_by(|&a, &b| cmp(a, b)),
    }
}

fn partition_slice<T: Sortable>(row: &mut [T], positions: &[usize], desc: bool) {
    let cmp = if desc {
        T::numpy_cmp_desc
    } else {
        T::numpy_cmp
    };
    if row.len() <= 16 {
        row.sort_unstable_by(|&a, &b| cmp(a, b));
        return;
    }
    if !desc && T::quick_select(row, positions) {
        return;
    }
    let mut from = 0usize;
    for &p in positions {
        if p >= from && from < row.len() {
            row[from..].select_nth_unstable_by(p - from, |&a, &b| cmp(a, b));
            from = p + 1;
        }
    }
}

/// The positions of the elements of `row` in the order of a partition at `k`: those less than the
/// `k`th of a sort, those equal to it and the others, each in order. `None` where it is a NaN.
fn arg_partition<T: Sortable>(row: &[T], k: usize) -> Option<Vec<usize>> {
    let mut sorted = row.to_vec();
    partition_slice(&mut sorted, &[k], false);
    let middle = sorted[k];
    if middle.is_nan_val() {
        return None;
    }
    Some(T::sides(row, middle))
}

/// `select_nth_unstable` at each of the ascending `positions`, each on what follows the last.
fn select_all<K: Ord>(v: &mut [K], positions: &[usize]) {
    let mut from = 0usize;
    for &p in positions {
        if p >= from && from < v.len() {
            v[from..].select_nth_unstable(p - from);
            from = p + 1;
        }
    }
}

/// Sorts `a` along `axis` (or flattened when `None`), returning a new array.
pub fn sort(a: &Array, axis: Option<isize>, kind: SortKind) -> Result<Array> {
    let (src, ax) = match axis {
        None => (a.try_flatten(Order::C)?, 0usize),
        Some(ax) => {
            let resolved = resolve_axis(ax, a.ndim())?;
            (a.try_copy_with(CopyOrder::K)?, resolved)
        }
    };
    sort_in_place(ArrayMut::alias(&src), ax as isize, kind)?;
    Ok(src)
}

/// `sort` on a native copy of `a`, written back to `a` in its byte order.
fn sorted_native(a: &Array, sort: impl FnOnce(&Array) -> Result<()>) -> Result<()> {
    through_native(a, |native| sort(native).map(|()| native.clone())).map(drop)
}

/// Sorts `a` in place along `axis`.
pub fn sort_in_place(a: ArrayMut<'_>, axis: isize, kind: SortKind) -> Result<()> {
    let a = a.get();
    if !a.dtype().is_native() {
        return sorted_native(a, |a| sort_in_place(ArrayMut::alias(a), axis, kind));
    }
    if !a.dtype().is_numeric() {
        return crate::element::sort_in_place(a, axis, kind, false);
    }
    with_numeric!(a.dtype(), T => {
        a.update_rows::<T>(axis, |_, row| sort_slice(row, kind, false))
    })
}

/// Sorts `a` in place along `axis`, largest first; NaNs stay last (`sort(descending=True)`).
///
/// ```
/// use numers::Array;
/// use numers::sort::{SortKind, sort_descending_in_place};
///
/// let mut a = Array::from_vec(vec![1.0, f64::NAN, 3.0], &[3])?;
/// sort_descending_in_place(a.writer()?, -1, SortKind::Quicksort)?;
/// let v = a.to_vec::<f64>().unwrap();
/// assert!(v[..2] == [3.0, 1.0] && v[2].is_nan());
/// # Ok::<(), numers::Error>(())
/// ```
pub fn sort_descending_in_place(a: ArrayMut<'_>, axis: isize, kind: SortKind) -> Result<()> {
    let a = a.get();
    if !a.dtype().is_native() {
        return sorted_native(a, |a| {
            sort_descending_in_place(ArrayMut::alias(a), axis, kind)
        });
    }
    if !a.dtype().is_numeric() {
        return crate::element::sort_in_place(a, axis, kind, true);
    }
    with_numeric!(a.dtype(), T => {
        a.update_rows::<T>(axis, |_, row| sort_slice(row, kind, true))
    })
}

/// Returns indices that sort `a` along `axis`.
pub fn argsort(a: &Array, axis: Option<isize>, kind: SortKind) -> Result<Array> {
    argsort_impl(a, axis, kind, false)
}

/// Returns indices that sort `a` along `axis`, largest first and NaNs last. Equal elements keep
/// their order: this is not the reverse of [`argsort`].
pub fn argsort_descending(a: &Array, axis: Option<isize>, kind: SortKind) -> Result<Array> {
    argsort_impl(a, axis, kind, true)
}

fn argsort_impl(a: &Array, axis: Option<isize>, kind: SortKind, descending: bool) -> Result<Array> {
    if !a.dtype().is_numeric() {
        return crate::element::argsort(a, axis, kind, descending);
    }
    let (src, ax) = prep_axis(a, axis)?;
    if src.is_empty() {
        return Array::zeros(INTP, src.shape(), Order::C);
    }
    let mut out = Array::zeros(INTP, src.shape(), Order::C)?;
    with_numeric!(src.dtype(), T => {
        if INTP == DType::I64 {
            argsort_rows::<T, i64>(&src, ax, kind, descending, &mut out)?;
        } else {
            argsort_rows::<T, i32>(&src, ax, kind, descending, &mut out)?;
        }
    });
    Ok(out)
}

/// Fills `pairs` with the positions and elements of `row` in sorted order, by comparison. It does
/// not depend on the type of the indices, so it is compiled once for each element type.
fn sort_indexed<T: Sortable>(row: &[T], pairs: &mut Vec<(usize, T)>, kind: SortKind, desc: bool) {
    let cmp = if desc {
        T::numpy_cmp_desc
    } else {
        T::numpy_cmp
    };
    pairs.clear();
    pairs.extend(row.iter().copied().enumerate());
    match kind {
        SortKind::Quicksort | SortKind::Heapsort => {
            pairs.sort_unstable_by(|&(ia, va), &(ib, vb)| cmp(va, vb).then_with(|| ia.cmp(&ib)));
        }
        SortKind::Mergesort | SortKind::Stable => {
            pairs.sort_by(|&(_, va), &(_, vb)| cmp(va, vb));
        }
    }
}

/// The argsort of each row of `src` along `ax` into the C-contiguous `out` of its shape.
fn argsort_rows<T: Sortable, O: radix::Index + Item>(
    src: &Array,
    ax: usize,
    kind: SortKind,
    descending: bool,
    out: &mut Array,
) -> Result<()> {
    let out_es = out.element_strides();
    let ax_stride = out_es[ax] as usize;
    let outer_strides: Vec<usize> = out_es
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != ax)
        .map(|(_, &s)| s as usize)
        .collect();
    let slice = out.as_mut_slice::<O>().expect("C-contiguous");
    let mut pairs: Vec<(usize, T)> = Vec::new();
    let mut strided: Vec<O> = Vec::new();
    src.for_each_row::<T>(ax as isize, |idx, row| {
        let base: usize = idx.iter().zip(&outer_strides).map(|(&c, &s)| c * s).sum();
        let dst = if ax_stride == 1 {
            &mut slice[base..base + row.len()]
        } else {
            strided.clear();
            strided.resize(row.len(), O::at(0));
            &mut strided[..]
        };
        if !T::radix_argsort(row, descending, dst) {
            sort_indexed(row, &mut pairs, kind, descending);
            for (o, &(i, _)) in dst.iter_mut().zip(&pairs) {
                *o = O::at(i);
            }
        }
        if ax_stride != 1 {
            for (j, &p) in strided.iter().enumerate() {
                slice[base + j * ax_stride] = p;
            }
        }
    })
}

/// Whether two neighbours along `axis` of `sorted`, which is, are equal.
pub(crate) fn has_ties(sorted: &Array, axis: isize) -> Result<bool> {
    let mut found = false;
    with_numeric!(sorted.dtype(), T => {
        sorted.for_each_row::<T>(axis, |_, row| {
            found = found || row.windows(2).any(|w| T::numpy_cmp(w[0], w[1]).is_eq());
        })
    })?;
    Ok(found)
}

/// Partitions `a` at `kth` along `axis`, returning a new array.
pub fn partition(a: &Array, kth: &[isize], axis: Option<isize>) -> Result<Array> {
    let (src, ax) = match axis {
        None => (a.try_flatten(Order::C)?, 0usize),
        Some(ax) => {
            let resolved = resolve_axis(ax, a.ndim())?;
            (a.try_copy_with(CopyOrder::K)?, resolved)
        }
    };
    partition_in_place(ArrayMut::alias(&src), kth, ax as isize)?;
    Ok(src)
}

/// Partitions `a` in place at `kth` along `axis`.
pub fn partition_in_place(a: ArrayMut<'_>, kth: &[isize], axis: isize) -> Result<()> {
    partition_impl(a.get(), kth, axis, false)
}

/// Partitions `a` in place at `kth` along `axis` as [`sort_descending_in_place`] orders: larger elements
/// before the `kth`, and NaNs last (`partition(descending=True)`).
///
/// ```
/// use numers::Array;
/// use numers::sort::partition_descending_in_place;
///
/// let mut a = Array::from_vec(vec![1.0, f64::NAN, 3.0, 2.0], &[4])?;
/// partition_descending_in_place(a.writer()?, &[1], -1)?;
/// assert_eq!(a.to_vec::<f64>().unwrap()[..2], [3.0, 2.0]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn partition_descending_in_place(a: ArrayMut<'_>, kth: &[isize], axis: isize) -> Result<()> {
    partition_impl(a.get(), kth, axis, true)
}

fn partition_impl(a: &Array, kth: &[isize], axis: isize, desc: bool) -> Result<()> {
    if !a.dtype().is_native() {
        return sorted_native(a, |a| partition_impl(a, kth, axis, desc));
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let positions = resolve_kth(kth, a.shape()[ax], a.is_empty())?;
    // Other dtypes (records, strings) are sorted whole, which partitions them too.
    if !a.dtype().is_numeric() {
        return crate::element::sort_in_place(a, axis, SortKind::Stable, desc);
    }
    with_numeric!(a.dtype(), T => {
        a.update_rows::<T>(axis, |_, row| partition_slice(row, &positions, desc))
    })
}

/// Returns indices that partition `a` at `kth` along `axis`.
pub fn argpartition(a: &Array, kth: &[isize], axis: Option<isize>) -> Result<Array> {
    argpartition_impl(a, kth, axis, false)
}

/// Returns indices that partition `a` at `kth` along `axis` as [`partition_descending_in_place`] does.
pub fn argpartition_descending(a: &Array, kth: &[isize], axis: Option<isize>) -> Result<Array> {
    argpartition_impl(a, kth, axis, true)
}

fn argpartition_impl(a: &Array, kth: &[isize], axis: Option<isize>, desc: bool) -> Result<Array> {
    let (src, ax) = prep_axis(a, axis)?;
    let positions = resolve_kth(kth, src.shape()[ax], src.is_empty())?;
    if !a.dtype().is_numeric() {
        return crate::element::argsort(&src, Some(ax as isize), SortKind::Stable, desc);
    }
    if src.is_empty() {
        return Array::zeros(INTP, src.shape(), Order::C);
    }
    // ponytail: larger elements first takes the comparison below, without the faster ways.
    if !desc
        && INTP == DType::I64
        && src.ndim() == 1
        && let [k] = positions[..]
        && src.len() > 16
    {
        let order = with_numeric!(src.dtype(), T => {
            src.as_slice::<T>().and_then(|row| arg_partition(row, k))
        });
        if let Some(order) = order {
            // In the memory of `order`, which is what `collect` does here.
            let order: Vec<i64> = order.into_iter().map(|i| i as i64).collect();
            return Array::from_vec(order, src.shape());
        }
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
        let cmp = if desc { T::numpy_cmp_desc } else { T::numpy_cmp };
        let mut pairs: Vec<(usize, T)> = Vec::new();
        let (mut narrow, mut wide): (Vec<u64>, Vec<u128>) = (Vec::new(), Vec::new());
        src.for_each_row::<T>(ax as isize, |idx, row| {
            let base: usize = idx.iter().zip(&outer_strides).map(|(&c, &s)| c * s).sum();
            if !desc
                && let [k] = positions[..]
                && row.len() > 16
                && let Some(order) = arg_partition(row, k)
            {
                rows_out.push((base, order));
                return;
            }
            // A type with a radix key: the key and the position in one integer, which orders as
            // the comparison below with its tie-break (so the result is the same) and compares in
            // one or two instructions: a u64 for keys of up to 32 bits, else a u128.
            if !desc && row.len() > 16 && row.first().and_then(|&v| T::key_u64(v)).is_some() {
                let key = |v: T| T::key_u64(v).unwrap_or(u64::MAX);
                let order: Vec<usize> = if size_of::<T>() <= 4 && u32::try_from(row.len()).is_ok() {
                    narrow.clear();
                    narrow.extend(row.iter().enumerate().map(|(i, &v)| key(v) << 32 | i as u64));
                    select_all(&mut narrow, &positions);
                    narrow.iter().map(|&k| k as u32 as usize).collect()
                } else {
                    wide.clear();
                    wide.extend(row.iter().enumerate().map(|(i, &v)| u128::from(key(v)) << 64 | i as u128));
                    select_all(&mut wide, &positions);
                    wide.iter().map(|&k| k as u64 as usize).collect()
                };
                rows_out.push((base, order));
                return;
            }
            pairs.clear();
            pairs.extend(row.iter().copied().enumerate());
            if pairs.len() <= 16 {
                pairs.sort_unstable_by(|&(ia, va), &(ib, vb)| {
                    cmp(va, vb).then_with(|| ia.cmp(&ib))
                });
            } else {
                let mut from = 0usize;
                for &p in &positions {
                    if p >= from && from < pairs.len() {
                        pairs[from..].select_nth_unstable_by(p - from, |&(ia, va), &(ib, vb)| {
                            cmp(va, vb).then_with(|| ia.cmp(&ib))
                        });
                        from = p + 1;
                    }
                }
            }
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
    if a.ndim() != 1 {
        return Err(Error::value(match a.ndim() {
            0 => "object of too small depth for desired array",
            _ => "object too deep for desired array",
        }));
    }
    let ordered_a = match sorter {
        None => a.clone(),
        Some(s) => {
            if s.ndim() != 1 {
                return Err(Error::dtype("could not parse sorter argument"));
            }
            if !s.dtype().is_integer() {
                return Err(Error::dtype("sorter must only contain integers"));
            }
            if s.len() != a.len() {
                return Err(Error::value("sorter.size must equal a.size"));
            }
            a.take(s, Some(0)).map_err(|e| match e {
                Error::IndexOutOfRange { .. } => Error::value("Sorter index out of range."),
                e => e,
            })?
        }
    };
    if !(a.dtype().is_numeric() && v.dtype().is_numeric()) {
        return crate::element::searchsorted(&ordered_a, v, side);
    }
    let common = promote_types(ordered_a.dtype(), v.dtype())?;
    let a_c = cast_array(&ordered_a, common)?;
    let v_c = cast_array(v, common)?;
    let mut positions = crate::memory::room(v_c.len())?;

    with_numeric!(common, T => {
        let a_vec = a_c.values::<T>()?;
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

/// The axes of `a` that `axes` names (all of them when `None`).
pub(crate) fn reduced_axes(axes: Option<&[isize]>, ndim: usize) -> Result<Vec<usize>> {
    let Some(axes) = axes else {
        return Ok((0..ndim).collect());
    };
    match normalize_axes(axes, ndim) {
        Ok(axes) => Ok(axes.to_vec()),
        Err(Error::InvalidValue) => Err(Error::value("repeated axis")),
        Err(e) => Err(e),
    }
}

/// The shape of `a` without the axes `reduced`, or with them kept as 1.
pub(crate) fn reduced_shape(a: &Array, reduced: &[usize], keepdims: bool) -> Vec<usize> {
    let sizes = a.shape().iter().enumerate();
    sizes
        .filter_map(|(i, &n)| match (reduced.contains(&i), keepdims) {
            (false, _) => Some(n),
            (true, true) => Some(1),
            (true, false) => None,
        })
        .collect()
}

/// Computes the median along `axis` (or flattened when `None`).
pub fn median(a: &Array, axis: Option<isize>, keepdims: bool) -> Result<Array> {
    median_with(a, axis.as_ref().map(std::slice::from_ref), keepdims, false)
}

/// The middle of the sorted `row`, or the two elements around it.
fn middle<T: Copy>(row: &mut [T], cmp: impl Fn(T, T) -> Ordering) -> (T, T) {
    let lo = (row.len() - 1) / 2;
    let (_, &mut a, right) = row.select_nth_unstable_by(lo, |&x, &y| cmp(x, y));
    let next = right.iter().copied().min_by(|&x, &y| cmp(x, y));
    match next {
        Some(b) if row.len().is_multiple_of(2) => (a, b),
        _ => (a, a),
    }
}

/// `numpy.median` over any number of `axes` (all of them when `None`), and `numpy.nanmedian` with
/// `ignore_nan`. The median of no elements is NaN, reported as an invalid operation.
///
/// ```
/// use numers::{Array, sort::median_with};
///
/// let a = Array::from_vec(vec![1.0, 2.0, f64::NAN, 5.0], &[2, 2])?;
/// assert_eq!(median_with(&a, Some(&[0, 1]), false, true)?.to_vec::<f64>(), Some(vec![2.0]));
/// assert!(median_with(&a, None, false, false)?.to_vec::<f64>().unwrap()[0].is_nan());
/// # Ok::<(), numers::Error>(())
/// ```
pub fn median_with(
    a: &Array,
    axes: Option<&[isize]>,
    keepdims: bool,
    ignore_nan: bool,
) -> Result<Array> {
    let dtype = a.dtype();
    // NumPy takes the mean of the middle elements, which datetimes do not have.
    if matches!(dtype, DType::Timedelta(_)) {
        return median_times(a, axes, keepdims, ignore_nan);
    }
    if dtype == DType::F128 {
        let half = Array::from_scalar(Scalar::F64(0.5))?;
        let opts = QuantileOptions {
            keepdims,
            ignore_nan,
            ..Default::default()
        };
        return float128_fn::quantile(a, &half, axes, opts);
    }
    let reduced = reduced_axes(axes, a.ndim())?;
    let out_shape = reduced_shape(a, &reduced, keepdims);
    let out_dtype = if dtype.is_float() || dtype.is_complex() {
        dtype
    } else {
        DType::F64
    };
    // The values are sorted in a copy of them.
    crate::memory::fits::<f64>(a.len())?;
    let count: usize = out_shape.iter().product();
    let n: usize = reduced.iter().map(|&ax| a.shape()[ax]).product();
    if count == 0 {
        return Array::zeros(out_dtype, &out_shape, Order::C);
    }
    if n == 0 {
        report(FpFlags::INVALID, "divide")?;
        let nan = Scalar::F64(f64::NAN).cast_unsafe(out_dtype)?;
        return Array::full(out_dtype, &out_shape, nan, Order::C);
    }
    let (src, ax) = match reduced[..] {
        [ax] => (a.clone(), ax as isize),
        _ => (lanes_last(a, &reduced)?, -1),
    };

    let mut all_nan = false;
    let out = match dtype {
        DType::C64 | DType::C128 => {
            let nan = Complex::new(f64::NAN, f64::NAN);
            let mut vals = Vec::with_capacity(count);
            src.astype(DType::C128)?
                .update_rows::<Complex<f64>>(ax, |_, row| {
                    let mut work: Vec<_> = row.iter().copied().filter(|z| !z.is_nan()).collect();
                    all_nan |= work.is_empty();
                    vals.push(
                        if work.is_empty() || !ignore_nan && work.len() < row.len() {
                            nan
                        } else {
                            let (x, y) = middle(&mut work, |x, y| cmp_complex(&x, &y));
                            (x + y) * 0.5
                        },
                    );
                })?;
            Array::from_vec(vals, &out_shape)?
        }
        _ => {
            let mut vals = Vec::with_capacity(count);
            let mut work: Vec<f64> = Vec::with_capacity(n);
            with_numeric!(dtype, T => {
                src.for_each_row::<T>(ax, |_, row| {
                    work.clear();
                    work.extend(row.iter().filter(|x| !x.is_nan_val()).map(|x| x.to_f64_lossy()));
                    all_nan |= work.is_empty();
                    vals.push(if work.is_empty() || !ignore_nan && work.len() < row.len() {
                        f64::NAN
                    } else {
                        let (x, y) = middle(&mut work, cmp_f64);
                        if x == y { x } else { 0.5 * (x + y) }
                    });
                })?;
            });
            Array::from_vec(vals, &out_shape)?
        }
    };
    if all_nan && ignore_nan {
        report(FpFlags::INVALID, "nanmedian")?;
    }
    out.astype(out_dtype)
}

/// [`median_with`] of timedeltas, on their `int64` counts: the sum of the two middle ones is checked
/// and halved toward zero, as NumPy adds and divides timedeltas.
fn median_times(
    a: &Array,
    axes: Option<&[isize]>,
    keepdims: bool,
    ignore_nan: bool,
) -> Result<Array> {
    let reduced = reduced_axes(axes, a.ndim())?;
    let out_shape = reduced_shape(a, &reduced, keepdims);
    let count: usize = out_shape.iter().product();
    let src = lanes_last(&a.view_as(DType::I64)?, &reduced)?;
    let mut vals = Vec::with_capacity(count);
    let mut all_nat = false;
    let mut overflow = false;
    if src.shape()[src.ndim() - 1] == 0 {
        if count > 0 {
            report(FpFlags::INVALID, "divide")?;
        }
        vals.resize(count, NAT);
    } else if count > 0 {
        let mut work = Vec::new();
        src.for_each_row::<i64>(-1, |_, row| {
            work.clear();
            work.extend(row.iter().copied().filter(|&v| v != NAT));
            all_nat |= work.is_empty();
            if work.is_empty() || !ignore_nan && work.len() < row.len() {
                return vals.push(NAT);
            }
            let (x, y) = middle(&mut work, |x, y| x.cmp(&y));
            if work.len() % 2 == 1 {
                return vals.push(x);
            }
            let sum = x.checked_add(y);
            overflow |= sum.is_none();
            vals.push(sum.map_or(NAT, |s| s / 2));
        })?;
    }
    if overflow {
        return Err(Error::Overflow);
    }
    if all_nat && ignore_nan {
        report(FpFlags::INVALID, "nanmedian")?;
    }
    Array::from_vec(vals, &out_shape)?.view_as(a.dtype())
}

/// NumPy's `lerp` of two times: `diff * t` is cut toward zero, and from the nearer end.
fn interpolate_times(a: i64, b: i64, part: f64, precision: DType) -> i64 {
    let diff = b.wrapping_sub(a) as f64;
    if part >= 0.5 {
        b.wrapping_sub((diff * round_to(precision, 1.0 - part)) as i64)
    } else {
        a.wrapping_add((diff * part) as i64)
    }
}

/// [`quantile_with`] of the lanes of times, as `int64` counts: a time that lies on an element is
/// that element, and NaT is the NaN.
fn quantile_times(
    src: &Array,
    qs: &[f64],
    out_shape: &[usize],
    precision: DType,
    opts: QuantileOptions<'_>,
) -> Result<Array> {
    let count: usize = out_shape.iter().product();
    let outer = count / qs.len();
    let mut picked = Vec::with_capacity(count);
    let mut all_nat = false;
    let mut work = Vec::new();
    src.for_each_row::<i64>(-1, |_, row| {
        work.clear();
        work.extend(row.iter().copied().filter(|&v| v != NAT));
        all_nat |= work.is_empty();
        if work.is_empty() || !opts.ignore_nan && work.len() < row.len() {
            picked.extend(qs.iter().map(|_| NAT));
            return;
        }
        work.sort_unstable();
        picked.extend(qs.iter().map(|&q| {
            match quantile_at(work.len(), q, opts.method, precision) {
                At::Element(i) => work[i],
                At::Between(i, j, part) => interpolate_times(work[i], work[j], part, precision),
            }
        }));
    })?;
    if all_nat && opts.ignore_nan {
        report(FpFlags::INVALID, "nanquantile")?;
    }
    // Rows of quantiles to quantiles of rows.
    let source = |k: usize| (k % outer) * qs.len() + k / outer;
    Array::from_vec((0..count).map(|k| picked[source(k)]).collect(), out_shape)
}

/// Where a quantile lies in a sorted row.
enum At {
    /// On this element.
    Element(usize),
    /// Between two elements, this far from the first.
    Between(usize, usize, f64),
}

/// NumPy's "virtual index" of `q` in a sorted row of `n`, computed in the precision of `q`.
fn quantile_at(n: usize, q: f64, method: QuantileMethod, precision: DType) -> At {
    use QuantileMethod::*;
    // Every step rounds, as NumPy's arithmetic on an array of this precision does.
    let r = |x: f64| round_to(precision, x);
    let count = n as f64;
    let hyndman_fan = |alpha: f64, beta: f64| {
        let shift = r(r(alpha) + r(q * r(1.0 - alpha - beta)));
        r(r(r(count * q) + shift) - 1.0)
    };
    let at = match method {
        Linear | Lower | Higher | Midpoint | Nearest => r((count - 1.0) * q),
        InvertedCdf | AveragedInvertedCdf => r(r(count * q) - 1.0),
        ClosestObservation => r(r(r(count * q) - 1.0) - 0.5),
        InterpolatedInvertedCdf => hyndman_fan(0.0, 1.0),
        Hazen => hyndman_fan(0.5, 0.5),
        Weibull => hyndman_fan(0.0, 0.0),
        MedianUnbiased => hyndman_fan(1.0 / 3.0, 1.0 / 3.0),
        NormalUnbiased => hyndman_fan(3.0 / 8.0, 3.0 / 8.0),
    };
    let low = at.floor();
    let on_low = at == low;
    let element = |i: f64| At::Element((i.max(0.0) as usize).min(n - 1));
    match method {
        Lower => element(low),
        Higher => element(at.ceil()),
        Nearest => element(at.round_ties_even()),
        InvertedCdf => element(if on_low { low } else { low + 1.0 }),
        ClosestObservation => {
            let odd = low.rem_euclid(2.0) == 1.0;
            element(if on_low && odd { low } else { low + 1.0 })
        }
        _ if at < 0.0 => At::Element(0),
        _ if at >= count - 1.0 => At::Element(n - 1),
        _ => {
            let part = match method {
                Midpoint if on_low => 0.0,
                Midpoint => 0.5,
                AveragedInvertedCdf if on_low => 0.5,
                AveragedInvertedCdf => 1.0,
                _ => at - low,
            };
            At::Between(low as usize, low as usize + 1, part)
        }
    }
}

fn round_to(precision: DType, x: f64) -> f64 {
    match precision {
        DType::F16 => crate::half::f16::from_f64(x).to_f64(),
        DType::F32 => f64::from(x as f32),
        _ => x,
    }
}

fn interpolate(a: f64, b: f64, part: f64) -> f64 {
    if a == b || part == 0.0 {
        a
    } else if part >= 0.5 {
        b - (b - a) * (1.0 - part)
    } else {
        a + (b - a) * part
    }
}

/// `a` with the axes `reduced` joined into one last axis.
pub(crate) fn lanes_last(a: &Array, reduced: &[usize]) -> Result<Array> {
    let kept = (0..a.ndim()).filter(|i| !reduced.contains(i));
    let order: Vec<usize> = kept.chain(reduced.iter().copied()).collect();
    let moved = a.permute(&order)?;
    let outer = a.ndim() - reduced.len();
    let len = moved.shape()[outer..].iter().product();
    let shape: Vec<usize> = moved.shape()[..outer]
        .iter()
        .copied()
        .chain([len])
        .collect();
    crate::shape::reshape(&moved, &shape, Order::C, None)
}

/// `numpy.quantile` and its relatives, with all their options, over any number of `axes` (all of
/// them when `None`). The axes of `q` (at most 2) come first in the result.
///
/// ```
/// use numers::Array;
/// use numers::sort::{QuantileMethod, QuantileOptions, quantile_with};
///
/// let a = Array::from_vec(vec![1.0, 2.0, 3.0, f64::NAN], &[4])?;
/// let q = Array::from_vec(vec![0.4], &[])?;
/// let mut opts = QuantileOptions { method: QuantileMethod::Hazen, ..Default::default() };
/// assert!(quantile_with(&a, &q, None, opts)?.to_vec::<f64>().unwrap()[0].is_nan());
/// opts.ignore_nan = true;
/// assert_eq!(quantile_with(&a, &q, None, opts)?.to_vec::<f64>(), Some(vec![1.7000000000000002]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn quantile_with(
    a: &Array,
    q: &Array,
    axes: Option<&[isize]>,
    opts: QuantileOptions<'_>,
) -> Result<Array> {
    // The values are sorted in a copy of them.
    crate::memory::fits::<f64>(a.len())?;
    let dtype = a.dtype();
    if dtype == DType::F128 {
        return float128_fn::quantile(a, q, axes, opts);
    }
    let time = dtype.is_time() && opts.weights.is_none();
    // Whole quantiles (the minimum and the maximum) need no interpolation either.
    let whole = (q.dtype().is_integer() || q.dtype().is_bool()) && !opts.percent;
    let discrete = opts.method.is_discrete() || (opts.method == QuantileMethod::Linear && whole);
    if dtype.is_complex()
        || !(dtype.is_numeric() || time)
        || q.dtype().is_complex()
        || !q.dtype().is_numeric()
        || q.ndim() > 2
        || (opts.weights.is_some() && opts.method != QuantileMethod::InvertedCdf)
    {
        return Err(Error::InvalidValue);
    }
    if dtype.is_bool() && !discrete {
        // There is no difference of two booleans to interpolate with.
        return Err(Error::UnsupportedDType {
            op: "quantile",
            dtype,
        });
    }
    let mut precision = match q.dtype() {
        d if d.is_float() => d,
        _ => DType::F64,
    };
    if opts.percent && dtype.is_float() {
        precision = promote_types(precision, dtype)?;
    }
    let mut qs = Vec::with_capacity(q.len());
    cast_array(q, DType::F64)?.for_each_strided::<f64>(|raw| {
        qs.push(if opts.percent {
            round_to(precision, raw / 100.0)
        } else {
            raw
        });
    })?;
    if qs.iter().any(|q| !(0.0..=1.0).contains(q)) {
        return Err(Error::InvalidValue);
    }

    let reduced = reduced_axes(axes, a.ndim())?;
    let rest = reduced_shape(a, &reduced, opts.keepdims);
    let out_shape: Vec<usize> = q.shape().iter().copied().chain(rest).collect();
    let out_dtype = match dtype {
        _ if discrete || time => dtype,
        d if !opts.weak_q => promote_types(d, precision)?,
        d if d.is_float() => d,
        _ => DType::F64,
    };
    let src = lanes_last(a, &reduced)?;
    let n = src.shape()[src.ndim() - 1];
    let count: usize = out_shape.iter().product();
    if count == 0 {
        return Array::zeros(out_dtype, &out_shape, Order::C);
    }
    if n == 0 {
        if opts.ignore_nan && time {
            return Array::from_vec(vec![NAT; count], &out_shape)?.view_as(dtype);
        }
        if !opts.ignore_nan || !out_dtype.is_float() {
            return Err(Error::Empty);
        }
        report(FpFlags::INVALID, "nanquantile")?;
        let nan = Scalar::F64(f64::NAN).cast_unsafe(out_dtype)?;
        return Array::full(out_dtype, &out_shape, nan, Order::C);
    }
    let weights = match opts.weights {
        None => None,
        Some(w) => Some(lane_weights(w, a, axes.map(|_| &reduced[..]))?),
    };

    if time {
        let lanes = src.view_as(DType::I64)?;
        return quantile_times(&lanes, &qs, &out_shape, precision, opts)?.view_as(dtype);
    }

    let outer = count / qs.len();
    let mut all_nan = false;
    let mut bad_weights = false;
    let out = with_numeric!(dtype, T => {
        // One value per quantile for each row: elements for the discrete methods, else numbers.
        let mut picked: Vec<T> = Vec::new();
        let mut numbers: Vec<f64> = Vec::new();
        let mut row_at = 0;
        let mut work: Vec<(T, f64)> = Vec::new();
        let mut vals: Vec<T> = Vec::new();
        let mut wanted: Vec<usize> = Vec::new();
        src.for_each_row::<T>(-1, |_, row| {
            let w = weights.as_ref().map(|w| &w[row_at * n..][..n]);
            row_at += 1;
            if w.is_none() {
                // Only the elements at the quantiles are put in place, as NumPy's partition does:
                // a selection for each, each in what the one before left above it.
                vals.clear();
                vals.extend_from_slice(row);
                let nan = vals.iter().copied().find(|x| x.is_nan_val());
                if opts.ignore_nan && nan.is_some() {
                    vals.retain(|x| !x.is_nan_val());
                    all_nan |= vals.is_empty();
                }
                if let Some(nan) = nan.filter(|_| !opts.ignore_nan || vals.is_empty()) {
                    picked.extend(qs.iter().filter(|_| discrete).map(|_| nan));
                    numbers.extend(qs.iter().filter(|_| !discrete).map(|_| f64::NAN));
                    return;
                }
                let ats: Vec<At> = qs
                    .iter()
                    .map(|&q| quantile_at(vals.len(), q, opts.method, precision))
                    .collect();
                wanted.clear();
                for at in &ats {
                    match *at {
                        At::Element(i) => wanted.push(i),
                        At::Between(i, j, _) => wanted.extend([i, j]),
                    }
                }
                wanted.sort_unstable();
                wanted.dedup();
                let mut from = 0;
                for &k in &wanted {
                    vals[from..].select_nth_unstable_by(k - from, |x, y| T::numpy_cmp(*x, *y));
                    from = k + 1;
                }
                for at in ats {
                    let value = |i: usize| vals[i].to_f64_lossy();
                    match at {
                        At::Element(i) | At::Between(i, ..) if discrete => picked.push(vals[i]),
                        At::Element(i) => numbers.push(value(i)),
                        At::Between(i, j, part) => {
                            numbers.push(interpolate(value(i), value(j), part));
                        }
                    }
                }
                return;
            }
            work.clear();
            work.extend(row.iter().enumerate().map(|(i, &x)| (x, w.map_or(1.0, |w| w[i]))));
            let nan = work.iter().copied().find(|x| x.0.is_nan_val());
            if opts.ignore_nan {
                work.retain(|x| !x.0.is_nan_val());
                all_nan |= work.is_empty();
            }
            if let Some((nan, _)) = nan.filter(|_| !opts.ignore_nan || work.is_empty()) {
                picked.extend(qs.iter().filter(|_| discrete).map(|_| nan));
                numbers.extend(qs.iter().filter(|_| !discrete).map(|_| f64::NAN));
                return;
            }
            work.sort_by(|x, y| T::numpy_cmp(x.0, y.0));
            match weighted_cdf(&work, precision) {
                Some(cdf) => picked.extend(qs.iter().map(|&q| {
                    work[cdf.partition_point(|&c| c < q).min(work.len() - 1)].0
                })),
                None => bad_weights = true,
            }
        })?;
        if bad_weights {
            return Err(Error::InvalidValue);
        }
        // Rows of quantiles to quantiles of rows.
        let source = |k: usize| (k % outer) * qs.len() + k / outer;
        if discrete {
            Array::from_vec((0..count).map(|k| picked[source(k)]).collect(), &out_shape)?
        } else {
            Array::from_vec((0..count).map(|k| numbers[source(k)]).collect(), &out_shape)?
        }
    });
    if all_nan {
        report(FpFlags::INVALID, "nanquantile")?;
    }
    out.astype(out_dtype)
}

/// The weights of every element of `a`, in the order of the rows of [`lanes_last`].
fn lane_weights(w: &Array, a: &Array, reduced: Option<&[usize]>) -> Result<Vec<f64>> {
    let all: Vec<usize> = (0..a.ndim()).collect();
    let full = if w.shape() == a.shape() {
        w.clone()
    } else {
        let axes = reduced.ok_or(Error::ShapeMismatch)?;
        if !w.shape().iter().eq(axes.iter().map(|&ax| &a.shape()[ax])) {
            return Err(Error::ShapeMismatch);
        }
        let mut order: Vec<usize> = (0..axes.len()).collect();
        order.sort_by_key(|&i| axes[i]);
        let mut shape = vec![1; a.ndim()];
        for &ax in axes {
            shape[ax] = a.shape()[ax];
        }
        crate::shape::reshape(&w.permute(&order)?, &shape, Order::C, None)?
            .broadcast_to(a.shape())?
    };
    let rows = lanes_last(&full, reduced.unwrap_or(&all))?;
    cast_array(&rows, DType::F64)?
        .to_vec::<f64>()
        .filter(|w| !w.iter().any(|&x| x < 0.0))
        .ok_or(Error::InvalidValue)
}

/// The cumulative share of the weights of sorted elements, `None` if their sum is no positive
/// finite number. Leading zeros become -1, so that the quantile 0 skips elements without weight.
fn weighted_cdf<T>(sorted: &[(T, f64)], precision: DType) -> Option<Vec<f64>> {
    let mut cdf = Vec::with_capacity(sorted.len());
    let mut sum = 0.0;
    for &(_, w) in sorted {
        sum += w;
        cdf.push(sum);
    }
    if !sum.is_finite() || sum == 0.0 {
        return None;
    }
    for c in &mut cdf {
        *c = if *c == 0.0 {
            -1.0
        } else {
            round_to(precision, *c / sum)
        };
    }
    Some(cdf)
}

/// Computes `q`-th percentiles (`0..=100`) along `axis` (or flattened when `None`).
pub fn percentile(
    a: &Array,
    q: &Array,
    axis: Option<isize>,
    method: QuantileMethod,
    keepdims: bool,
) -> Result<Array> {
    let opts = QuantileOptions {
        method,
        percent: true,
        keepdims,
        weak_q: true,
        ..Default::default()
    };
    quantile_with(a, q, axis.as_ref().map(std::slice::from_ref), opts)
}

/// Computes `q`-th quantiles (`0..=1`) along `axis` (or flattened when `None`).
pub fn quantile(
    a: &Array,
    q: &Array,
    axis: Option<isize>,
    method: QuantileMethod,
    keepdims: bool,
) -> Result<Array> {
    let opts = QuantileOptions {
        method,
        keepdims,
        weak_q: true,
        ..Default::default()
    };
    quantile_with(a, q, axis.as_ref().map(std::slice::from_ref), opts)
}

fn intp_array(vals: Vec<usize>, shape: &[usize]) -> Result<Array> {
    if INTP == DType::I64 {
        let v: Vec<i64> = vals.into_iter().map(|x| x as i64).collect();
        Array::from_vec(v, shape)
    } else {
        let v: Vec<i32> = vals.into_iter().map(|x| x as i32).collect();
        Array::from_vec(v, shape)
    }
}

/// What [`unique_with`] computes and how.
#[derive(Clone, Copy, Debug)]
pub struct UniqueOptions {
    /// Also the position of the first of each unique element.
    pub index: bool,
    /// Also the position in the result of every input element.
    pub inverse: bool,
    /// Also how many times each unique element occurs.
    pub counts: bool,
    /// All NaNs are one element (the default). It has no effect with `axis`: rows with a NaN always
    /// differ.
    pub equal_nan: bool,
    /// Finds the unique slices along this axis, not elements.
    pub axis: Option<isize>,
}

impl Default for UniqueOptions {
    fn default() -> Self {
        UniqueOptions {
            index: false,
            inverse: false,
            counts: false,
            equal_nan: true,
            axis: None,
        }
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
    let opts = UniqueOptions {
        index: return_index,
        inverse: return_inverse,
        counts: return_counts,
        ..Default::default()
    };
    unique_with(a, opts)
}

/// `numpy.unique(a, sorted=False)`: the different elements in no promised order. Unlike [`unique`],
/// it takes `StringDType` arrays with missing strings that have no order.
pub fn unique_unsorted(a: &Array, equal_nan: bool) -> Result<Array> {
    if a.dtype().is_vstring() {
        return crate::vstring::unique_unsorted(a);
    }
    let opts = UniqueOptions {
        equal_nan,
        ..Default::default()
    };
    unique_with(a, opts).map(|r| r.values)
}

/// `numpy.unique` with all its options. With `axis`, slices are ordered element by element and the
/// inverse is 1-d; without it, the inverse has the shape of `a`.
///
/// ```
/// use numers::Array;
/// use numers::sort::{UniqueOptions, unique_with};
///
/// let a = Array::from_vec(vec![1i64, 2, 0, 5, 1, 2], &[3, 2])?;
/// let opts = UniqueOptions { axis: Some(0), counts: true, ..Default::default() };
/// let u = unique_with(&a, opts)?;
/// assert_eq!(u.values.to_vec::<i64>(), Some(vec![0, 5, 1, 2]));
/// assert_eq!(u.counts.unwrap().to_vec::<i64>(), Some(vec![1, 2]));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn unique_with(a: &Array, opts: UniqueOptions) -> Result<UniqueResult> {
    let (return_index, return_inverse, return_counts) = (opts.index, opts.inverse, opts.counts);
    if !a.dtype().is_native() {
        let found = unique_with(&a.to_native()?, opts)?;
        return Ok(UniqueResult {
            values: found.values.in_order_of(a.dtype())?,
            ..found
        });
    }
    if !a.dtype().is_numeric() {
        return crate::element::unique(a, opts);
    }
    if let Some(axis) = opts.axis {
        let axis = resolve_axis(axis, a.ndim())?;
        if a.ndim() > 1 {
            return unique_slices(a, axis, opts);
        }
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
        let mut data = flat.values::<T>()?;
        // The stable order: the first of equal elements is the first in `a`.
        let mut order: Vec<usize> = Vec::new();
        if return_index || return_inverse {
            order.resize(n, 0);
            if !T::radix_argsort(&data, false, &mut order) {
                let mut pairs: Vec<(usize, T)> = data.iter().copied().enumerate().collect();
                pairs.sort_by(|&(_, va), &(_, vb)| T::numpy_cmp(va, vb));
                for (o, (i, _)) in order.iter_mut().zip(pairs) {
                    *o = i;
                }
            }
            data = order.iter().map(|&i| data[i]).collect();
        } else if !T::quick_sort(&mut data, true) && !T::radix_sort(&mut data, false, true) {
            data.sort_by(|&va, &vb| T::numpy_cmp(va, vb));
        }

        // With equal_nan every NaN (complex: either part) collapses into one entry.
        let same = |prev: T, x: T| match prev.is_nan_val() && x.is_nan_val() {
            true => opts.equal_nan,
            false => T::numpy_cmp(prev, x) == Ordering::Equal,
        };
        if !(return_index || return_inverse || return_counts) {
            data.dedup_by(|x, prev| same(*prev, *x));
            let n = data.len();
            return Ok(UniqueResult {
                values: Array::from_vec(data, &[n])?,
                indices: None,
                inverse: None,
                counts: None,
            });
        }
        let mut values_v: Vec<T> = Vec::new();
        let mut last: Option<T> = None;
        for (at, val) in data.into_iter().enumerate() {
            let idx = order.get(at).copied().unwrap_or(0);
            let is_new = match last {
                None => true,
                Some(prev) => !same(prev, val),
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

/// The unique slices of `a` along `axis`.
fn unique_slices(a: &Array, axis: usize, opts: UniqueOptions) -> Result<UniqueResult> {
    let n = a.shape()[axis];
    let rest = a.shape().iter().enumerate().filter(|&(i, _)| i != axis);
    let width: usize = rest.map(|(_, &d)| d).product();
    let rows = a.moveaxis(&[axis as isize], &[0])?.try_copy(Order::C)?;
    let mut order: Vec<usize> = (0..n).collect();
    let mut first = Vec::new();
    let mut counts = Vec::new();
    let mut inverse = vec![0usize; n];
    with_numeric!(a.dtype(), T => {
        let data = rows.values::<T>()?;
        let row = |i: usize| &data[i * width..(i + 1) * width];
        let cmp = |i: usize, j: usize| {
            let mut pairs = row(i).iter().zip(row(j)).map(|(&x, &y)| T::numpy_cmp(x, y));
            pairs.find(|&o| o != Ordering::Equal).unwrap_or(Ordering::Equal)
        };
        order.sort_by(|&i, &j| cmp(i, j));
        for (at, &i) in order.iter().enumerate() {
            let same = at > 0
                && cmp(order[at - 1], i) == Ordering::Equal
                && !row(i).iter().any(|x| x.is_nan_val());
            if same {
                *counts.last_mut().expect("a row before") += 1;
            } else {
                first.push(i);
                counts.push(1);
            }
            inverse[i] = first.len() - 1;
        }
    });
    let len = first.len();
    let first = intp_array(first, &[len])?;
    let values = a.take(&first, Some(axis as isize))?;
    let inverse = opts.inverse.then(|| intp_array(inverse, &[n]));
    let counts = opts.counts.then(|| intp_array(counts, &[len]));
    Ok(UniqueResult {
        values,
        indices: opts.index.then_some(first),
        inverse: inverse.transpose()?,
        counts: counts.transpose()?,
    })
}

impl Array {
    /// Returns a sorted copy along `axis` (or flattened when `None`).
    pub fn sort(&self, axis: Option<isize>, kind: SortKind) -> Result<Array> {
        sort(self, axis, kind)
    }

    /// Sorts `self` in place along `axis`.
    pub fn sort_in_place(&mut self, axis: isize, kind: SortKind) -> Result<()> {
        self.writer()?.sort_in_place(axis, kind)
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
    pub fn partition_in_place(&mut self, kth: &[isize], axis: isize) -> Result<()> {
        self.writer()?.partition_in_place(kth, axis)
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
        let b = arr(vec![RawBool(1), RawBool(0), RawBool(1), RawBool(0)], &[4]);
        assert!(
            sort(&b, Some(0), SortKind::Quicksort)
                .unwrap()
                .to_vec::<RawBool>()
                .unwrap()
                == [RawBool(0), RawBool(0), RawBool(1), RawBool(1)]
        );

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

        let mut ro = arr(vec![3i32, 1, 2], &[3]);
        ro.set_read_only();
        assert_eq!(
            sort_in_place(ro.writer().unwrap(), 0, SortKind::Quicksort).unwrap_err(),
            Error::ReadOnly
        );

        let mut s64 = [1usize; crate::layout::MAX_NDIM];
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

        let mut ip = arr(vec![5i32, 1, 4, 2, 3], &[5]);
        partition_in_place(ip.writer().unwrap(), &[1, 3], 0).unwrap();
        let ipv = ip.to_vec::<i32>().unwrap();
        assert_eq!(ipv[1], 2);
        assert_eq!(ipv[3], 4);

        let ap = argpartition(&arr(vec![5i32, 1, 4, 2, 3], &[5]), &[2], Some(0)).unwrap();
        assert_eq!(ap.to_vec::<i64>().unwrap()[2], 4);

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
