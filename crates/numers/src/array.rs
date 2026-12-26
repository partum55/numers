//! The single core array type [`Array`] on a shared [`Storage`] with hybrid 64D [`Layout`].

use std::sync::Arc;

use crate::dtype::{DType, Item};
use crate::element::Element;
use crate::error::{Error, Result};
use crate::index::{IndexItem, IndexValue};
use crate::layout::{CopyOrder, Layout, Order, Strides, checked_count, contiguous_strides};
#[cfg(feature = "ma")]
use crate::ma::{MaskedArray, Operand};
use crate::overlap;
use crate::scalar::Scalar;
use crate::sort::SortKind;
use crate::storage::Storage;
#[cfg(feature = "ma")]
use crate::ufunc::Ufunc;

/// An n-dimensional strided array of [`DType`] elements on a shared [`Storage`].
#[derive(Clone, Debug)]
pub struct Array {
    storage: Arc<Storage>,
    /// Bytes from the start of [`Self::storage`] to element `[0, 0, ...]`.
    offset: usize,
    dtype: DType,
    layout: Layout,
    writeable: bool,
}

/// Write access to the elements of an [`Array`]. Every function that writes into an array of the
/// caller takes one: from [`Array::writer`], which checks that nothing else can see the memory, or
/// from [`Array::writer_shared`], which trusts the caller. It gives no way to read the elements,
/// and cannot be cloned.
#[derive(Debug)]
pub struct ArrayMut<'a>(&'a Array);

impl<'a> ArrayMut<'a> {
    /// For arrays the library made itself.
    pub(crate) fn alias(a: &'a Array) -> Self {
        a.storage.note_write();
        ArrayMut(a)
    }

    pub(crate) fn get(self) -> &'a Array {
        self.0
    }

    pub(crate) fn peek(&self) -> &'a Array {
        self.0
    }

    /// The same access for a shorter time, to pass on and keep this one.
    pub fn reborrow(&mut self) -> ArrayMut<'_> {
        ArrayMut(self.0)
    }

    pub fn dtype(&self) -> DType {
        self.0.dtype
    }

    pub fn shape(&self) -> &[usize] {
        self.0.shape()
    }

    /// [`Array::set_scalar`].
    pub fn set_scalar(&mut self, index: &[usize], value: Scalar) -> Result<()> {
        self.0.write_scalar(index, value)
    }

    /// [`Array::set_element`].
    pub fn set_element(&mut self, index: &[usize], value: &Element) -> Result<()> {
        self.0.write_element(index, value)
    }

    /// [`Array::set`].
    pub fn set(&mut self, key: &[IndexItem], value: IndexValue<'_>) -> Result<()> {
        self.0.assign_key(key, value)
    }

    /// [`Array::for_each_strided_mut`].
    pub fn for_each_strided_mut<T: Item>(&mut self, f: impl FnMut(&mut T)) -> Result<()> {
        self.0.update_each(f)
    }

    /// [`Array::for_each_row_mut`].
    pub fn for_each_row_mut<T: Item>(
        &mut self,
        axis: isize,
        f: impl FnMut(&[usize], &mut [T]),
    ) -> Result<()> {
        self.0.update_rows(axis, f)
    }

    /// [`Array::sort_in_place`].
    pub fn sort_in_place(&mut self, axis: isize, kind: SortKind) -> Result<()> {
        crate::sort::sort_in_place(self.reborrow(), axis, kind)
    }

    /// [`Array::partition_in_place`].
    pub fn partition_in_place(&mut self, kth: &[isize], axis: isize) -> Result<()> {
        crate::sort::partition_in_place(self.reborrow(), kth, axis)
    }
}

#[cfg(feature = "ma")]
/// The writes of [`MaskedArray`] that views share; here because `ma` has no unsafe code.
impl MaskedArray {
    /// [`MaskedArray::set`] on data or a mask that views, clones or exports may use too.
    ///
    /// # Safety
    /// As for [`Array::writer_shared`].
    pub unsafe fn set_shared(
        &mut self,
        key: &[IndexItem],
        value: Option<&MaskedArray>,
    ) -> Result<()> {
        self.note_write();
        self.set_unchecked(key, value)
    }

    /// [`MaskedArray::set_by_masked_key`] on data or a mask that views, clones or exports may use too.
    ///
    /// # Safety
    /// As for [`Array::writer_shared`].
    pub unsafe fn set_by_masked_key_shared(
        &mut self,
        key: &[IndexItem],
        value: &MaskedArray,
    ) -> Result<()> {
        self.note_write();
        self.set_by_masked_key_unchecked(key, value)
    }

    /// [`MaskedArray::putmask`] on data or a mask that views, clones or exports may use too.
    ///
    /// # Safety
    /// As for [`Array::writer_shared`].
    pub unsafe fn putmask_shared(
        &mut self,
        cond: &MaskedArray,
        values: &MaskedArray,
    ) -> Result<()> {
        self.note_write();
        self.putmask_unchecked(cond, values)
    }

    /// [`MaskedArray::apply_inplace`] on data or a mask that views, clones or exports may use too.
    ///
    /// # Safety
    /// As for [`Array::writer_shared`].
    pub unsafe fn apply_inplace_shared(&mut self, op: Ufunc, b: Operand<'_>) -> Result<()> {
        self.note_write();
        self.apply_inplace_unchecked(op, b)
    }

    fn note_write(&self) {
        self.data.storage.note_write();
        if let Some(mask) = &self.mask {
            mask.storage.note_write();
        }
    }
}

/// What new memory holds.
#[derive(Clone, Copy)]
enum Fill {
    Zeros,
    /// Whatever was there, which may be read.
    Any,
    /// Nothing: every element of a number has to be written before it is read.
    Uninit,
}

impl Array {
    /// Write access to the elements, if this array alone uses its memory.
    ///
    /// # Errors
    /// [`Error::Shared`] if a view, a clone or an export (a Python buffer, a DLPack capsule) uses
    /// the memory too. [`Array::copy`] the array, or see [`Array::writer_shared`].
    ///
    /// ```
    /// use numers::{Array, Error, Scalar, manip};
    ///
    /// let mut a = Array::from_vec(vec![1.0_f64, 2.0], &[2])?;
    /// manip::copyto_scalar(a.writer()?, Scalar::F64(3.0), numers::Casting::SameKind, None)?;
    ///
    /// let view = a.slice(0, 0, 1, 1)?;
    /// assert_eq!(a.writer().unwrap_err(), Error::Shared);
    /// # drop(view);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn writer(&mut self) -> Result<ArrayMut<'_>> {
        if Arc::get_mut(&mut self.storage).is_none_or(|s| s.exports() > 0) {
            return Err(Error::Shared);
        }
        Ok(ArrayMut(self))
    }

    /// Write access to elements that views, clones or exports may use too, as writing through a
    /// view does in NumPy.
    ///
    /// # Safety
    /// While the result is used, no reference into this memory may be alive (from
    /// [`Array::as_slice`], [`Array::element_bytes`] or anything else that borrows elements), and
    /// no other thread may read or write the elements that are written.
    pub unsafe fn writer_shared(&self) -> ArrayMut<'_> {
        self.storage.note_write();
        ArrayMut(self)
    }

    /// Constructs an array on `storage` after validating rank (`<= MAX_NDIM`), alignment, and that
    /// every reachable element falls within `storage`.
    pub fn new(
        storage: Arc<Storage>,
        offset: usize,
        dtype: DType,
        shape: &[usize],
        strides: &[isize],
        writeable: bool,
    ) -> Result<Self> {
        Self::with_layout(
            storage,
            offset,
            dtype,
            Layout::new(shape, strides)?,
            writeable,
        )
    }

    fn with_layout(
        storage: Arc<Storage>,
        offset: usize,
        dtype: DType,
        layout: Layout,
        writeable: bool,
    ) -> Result<Self> {
        check_bounds(&storage, offset, dtype, &layout)?;
        if writeable && storage.is_read_only() {
            return Err(Error::ReadOnly);
        }
        Ok(Array {
            storage,
            offset,
            dtype,
            layout,
            writeable,
        })
    }

    /// Zero-initialized array of `dtype` and `shape` laid out in `order`.
    pub fn zeros(dtype: DType, shape: &[usize], order: Order) -> Result<Self> {
        Self::alloc(dtype, shape, order, Fill::Zeros)
    }

    /// [`Array::zeros`] whose elements hold nothing yet, for a result about to be written in full:
    /// numbers only, as anything else may have bytes that no element covers.
    ///
    /// # Safety
    /// Every element must be written before any is read or the array is shared.
    pub(crate) unsafe fn uninit(dtype: DType, shape: &[usize], order: Order) -> Result<Self> {
        Self::alloc(dtype, shape, order, Fill::Uninit)
    }

    fn alloc(dtype: DType, shape: &[usize], order: Order, fill: Fill) -> Result<Self> {
        let dtype = dtype.allocated();
        let layout = Layout::contiguous(shape, dtype.size(), order)?;
        // As `check_bounds`, which every view of the result goes through.
        crate::memory::addressable(shape, dtype.size())?;
        let bytes = layout.len() * dtype.size();
        let storage = match fill {
            // SAFETY: only for `uninit` and `alloc_k_order_uninit`, whose callers write every
            // element first.
            Fill::Uninit if dtype.is_numeric() => unsafe { Storage::uninit(bytes) },
            Fill::Any if dtype.takes_any_bytes() => Storage::unzeroed(bytes),
            _ => Storage::try_zeroed(bytes),
        };
        let storage = Arc::new(storage.map_err(|_| {
            Error::Memory(format!(
                "Unable to allocate {} for an array with shape {} and data type {}",
                crate::memory::size_text(bytes),
                crate::layout::shape_text(shape),
                dtype
            ))
        })?);
        Ok(Array {
            storage,
            offset: 0,
            dtype,
            layout,
            writeable: true,
        })
    }

    /// Array of `dtype` and `shape` with whatever its memory held before, to be written over: any
    /// numbers, dates and bytes. Text and records are zeros, as in [`Array::zeros`].
    ///
    /// As with `numpy.empty`, what an element holds before it is written may be a piece of what
    /// this process has freed.
    pub fn empty(dtype: DType, shape: &[usize], order: Order) -> Result<Self> {
        Self::alloc(dtype, shape, order, Fill::Any)
    }

    /// [`Array::empty`] in the memory order of [`Array::alloc_k_order`].
    pub(crate) fn empty_k_order(dtype: DType, shape: &[usize], inputs: &[&Array]) -> Result<Self> {
        Self::alloc_k(dtype, shape, inputs, Fill::Any)
    }

    /// One-initialized array of `dtype` and `shape` laid out in `order`.
    pub fn ones(dtype: DType, shape: &[usize], order: Order) -> Result<Self> {
        // There is nothing to set in elements without bytes.
        if matches!(dtype, DType::Opaque { size: 0, .. }) {
            return Self::zeros(dtype, shape, order);
        }
        if !dtype.is_native() {
            return Self::ones(dtype.native(), shape, order)?.in_order_of(dtype);
        }
        // NumPy makes ones of generic datetimes, though no integer converts to one.
        if let DType::Datetime(unit) = dtype
            && unit.is_generic()
        {
            return Self::filled(dtype, shape, &Scalar::Datetime(1, unit).into(), order);
        }
        // Ones of void are the bytes of an integer one.
        if let DType::Opaque { .. } = dtype {
            return Self::filled(DType::I64, shape, &Scalar::I64(1).into(), order)?.astype(dtype);
        }
        if !dtype.is_numeric() {
            return Self::filled(dtype, shape, &Scalar::I64(1).into(), order);
        }
        Self::full(dtype, shape, Scalar::one(dtype)?, order)
    }

    /// Array of `dtype` and `shape` filled with `value`.
    pub fn full(dtype: DType, shape: &[usize], value: Scalar, order: Order) -> Result<Self> {
        if !dtype.is_native() {
            return Self::full(dtype.native(), shape, value, order)?.in_order_of(dtype);
        }
        if dtype == DType::F128 {
            return Self::filled(dtype, shape, &value.into(), order);
        }
        let val = value.cast_checked(dtype)?;
        // Larger arrays are filled below, on threads. Up to this size the allocator reuses memory,
        // which one thread fills faster than several can touch new pages.
        let bytes = checked_count(shape).and_then(|n| n.checked_mul(dtype.size()));
        let small = bytes.is_some_and(|b| b < 32 << 20);
        if small
            && (order == Order::C || shape.len() <= 1)
            && let Some(out) = crate::create::full_c(dtype, shape, val)
        {
            return Ok(out);
        }
        let out = Self::zeros(dtype, shape, order)?;
        if out.is_empty() {
            return Ok(out);
        }
        if !matches!(dtype, DType::Opaque { .. }) {
            crate::create::fill_scalar_in_place(&out, val)?;
            return Ok(out);
        }
        let n = out.len();
        let es = dtype.size();
        let mut ptr = out.as_ptr();
        // SAFETY: `out` is contiguous, uniquely owned, and holds `n` aligned elements of `dtype`.
        unsafe {
            for _ in 0..n {
                val.write_to(ptr);
                ptr = ptr.add(es);
            }
        }
        Ok(out)
    }

    /// Row-major array taking ownership of `data` without copying it.
    pub fn from_vec<T: Item>(data: Vec<T>, shape: &[usize]) -> Result<Self> {
        let need = checked_count(shape).unwrap_or(usize::MAX);
        if need != data.len() {
            return Err(Error::LengthMismatch {
                data: data.len(),
                shape: need,
            });
        }
        let storage = Arc::new(Storage::from_vec(data));
        let strides = contiguous_strides(shape, T::DTYPE.size(), Order::C)?;
        Self::new(storage, 0, T::DTYPE, shape, &strides, true)
    }

    /// A 0-d array holding `scalar`.
    pub fn from_scalar(scalar: Scalar) -> Result<Self> {
        let dt = scalar.dtype();
        let out = Self::zeros(dt, &[], Order::C)?;
        // SAFETY: `out` holds one aligned element of `dt`.
        unsafe { scalar.write_to(out.as_ptr()) };
        Ok(out)
    }

    /// The type of the elements.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The number of axes.
    pub fn ndim(&self) -> usize {
        self.layout.ndim()
    }

    /// The shape and the strides.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The length of each axis.
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    /// Byte strides per axis, matching NumPy.
    pub fn strides(&self) -> &[isize] {
        self.layout.strides()
    }

    /// Element strides per axis. Exact for numbers, as [`Array::new`] checks their strides;
    /// elements of other dtypes may lie in records of another size, so use [`Self::strides`].
    pub fn element_strides(&self) -> Strides {
        self.layout.element_strides(self.dtype.size())
    }

    #[allow(dead_code)]
    pub(crate) fn element_strides_buf(&self) -> [isize; crate::layout::MAX_NDIM] {
        self.element_strides().to_buf(0)
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.layout.len()
    }

    /// Whether there are no elements.
    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    /// The bytes of one element.
    pub fn itemsize(&self) -> usize {
        self.dtype.size()
    }

    /// The bytes of all elements together, without the gaps between them.
    pub fn nbytes(&self) -> usize {
        self.len() * self.dtype.size()
    }

    /// The memory this array looks at, which views share.
    pub fn storage(&self) -> &Arc<Storage> {
        &self.storage
    }

    /// Byte offset from the start of [`Self::storage`] to element `[0, 0, ...]`.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Whether the elements may be changed through this array.
    pub fn is_writeable(&self) -> bool {
        self.writeable
    }

    /// Marks this handle read-only. Cannot be reversed.
    pub fn set_read_only(&mut self) {
        self.writeable = false;
    }

    /// Pointer to element `[0, 0, ...]`.
    pub fn as_ptr(&self) -> *mut u8 {
        // SAFETY: validated in `Array::new`.
        unsafe { self.storage.as_ptr().add(self.offset) }
    }

    /// Whether the elements lie without gaps in row-major order.
    pub fn is_c_contiguous(&self) -> bool {
        self.layout.is_c_contiguous(self.dtype.size())
    }

    /// Whether the elements lie without gaps in column-major order.
    pub fn is_f_contiguous(&self) -> bool {
        self.layout.is_f_contiguous(self.dtype.size())
    }

    /// Whether every element is at an address its type allows.
    pub fn is_aligned(&self) -> bool {
        let align = self.dtype.align().max(1);
        (self.as_ptr() as usize).is_multiple_of(align)
            && self
                .shape()
                .iter()
                .zip(self.strides())
                .all(|(&n, &s)| n <= 1 || s % align as isize == 0)
    }

    /// Whether both arrays look at the same storage, though perhaps at different elements.
    pub fn shares_storage(&self, other: &Array) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    fn byte_bounds(&self) -> (usize, usize) {
        if self.is_empty() {
            return (self.offset, self.offset);
        }
        let (mut low, mut high) = (self.offset as isize, self.offset as isize);
        for (&n, &s) in self.shape().iter().zip(self.strides()) {
            let reach = s * (n as isize - 1);
            if reach < 0 {
                low += reach;
            } else {
                high += reach;
            }
        }
        let end = high + self.dtype.size() as isize;
        (low as usize, end as usize)
    }

    /// The addresses that the elements of a non-empty array start at, in order, with neighbours
    /// joined into runs of the returned number of bytes.
    fn byte_runs(&self) -> (Vec<usize>, usize) {
        let (low, _) = self.byte_bounds();
        let base = self.storage.as_ptr() as usize + low;
        let mut axes: Vec<(usize, usize)> = self
            .shape()
            .iter()
            .zip(self.strides())
            .filter(|&(&n, &s)| n > 1 && s != 0)
            .map(|(&n, &s)| (s.unsigned_abs(), n))
            .collect();
        axes.sort_unstable();
        let mut run = self.dtype.size();
        let joined = axes
            .iter()
            .take_while(|&&(stride, n)| {
                let next = stride == run;
                run *= if next { n } else { 1 };
                next
            })
            .count();
        let mut starts = vec![base];
        for &(stride, n) in axes[joined..].iter().rev() {
            starts = starts
                .iter()
                .flat_map(|&s| (0..n).map(move |i| s + i * stride))
                .collect();
        }
        starts.sort_unstable();
        (starts, run)
    }

    /// Whether the memory that `self` and `other` span overlaps (`numpy.may_share_memory`), also
    /// when they were made apart on the same foreign memory.
    pub fn may_share_memory(&self, other: &Array) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        let range = |a: &Array| {
            let (low, high) = a.byte_bounds();
            let base = a.storage.as_ptr() as usize;
            (base + low, base + high)
        };
        let ((a_low, a_high), (b_low, b_high)) = (range(self), range(other));
        a_low < b_high && b_low < a_high
    }

    /// Whether any element of `self` overlaps one of `other` in memory (`numpy.shares_memory`).
    ///
    /// ```
    /// use numers::Array;
    ///
    /// let a = Array::from_vec(vec![1, 2, 3, 4], &[4])?;
    /// let (even, odd) = (a.slice(0, 0, 2, 2)?, a.slice(0, 1, 2, 2)?);
    /// assert!(even.may_share_memory(&odd) && !even.shares_memory(&odd));
    /// assert!(even.shares_memory(&a));
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn shares_memory(&self, other: &Array) -> bool {
        if !self.may_share_memory(other) || self.dtype.size() == 0 || other.dtype.size() == 0 {
            return false;
        }
        // Solves for the strides as NumPy does, which takes a few steps for the usual views. A
        // search that runs long falls back to listing every run of both arrays.
        let budget = 4 * (self.len() + other.len()) + 64;
        if let Some(found) = overlap::solve(&self.stride_terms(), &other.stride_terms(), budget) {
            return found;
        }
        let ((a, a_len), (b, b_len)) = (self.byte_runs(), other.byte_runs());
        b.iter().any(|&start| {
            let first = a.partition_point(|&s| s + a_len <= start);
            a.get(first).is_some_and(|&s| s < start + b_len)
        })
    }

    /// The address of the lowest element, the element size and each axis as (stride in bytes, length),
    /// strides made positive, for [`overlap::solve`].
    fn stride_terms(&self) -> overlap::Terms {
        let (low, _) = self.byte_bounds();
        overlap::Terms {
            base: self.storage.as_ptr() as usize as i128 + low as i128,
            size: self.dtype.size() as i128,
            axes: self
                .shape()
                .iter()
                .zip(self.strides())
                .filter(|&(&n, &s)| n > 1 && s != 0)
                .map(|(&n, &s)| (s.unsigned_abs() as i128, n as i128 - 1))
                .collect(),
        }
    }

    /// Conservative check for whether writing `self` could affect reads from `other`.
    pub fn may_overlap(&self, other: &Array) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        // By address: two arrays may hold the same memory by way of an exchange protocol.
        let span = |a: &Array| {
            let base = a.storage.as_ptr() as usize;
            let (low, high) = a.byte_bounds();
            (base.wrapping_add(low), base.wrapping_add(high))
        };
        let ((a_low, a_high), (b_low, b_high)) = (span(self), span(other));
        a_low < b_high && b_low < a_high
    }

    /// True when `self` and `other` reference the exact same elements in the exact same order.
    pub fn same_layout(&self, other: &Array) -> bool {
        self.shares_storage(other)
            && self.offset == other.offset
            && self.dtype == other.dtype
            && self.shape() == other.shape()
            && self.strides() == other.strides()
    }

    /// True if any axis of length > 1 has a zero stride (so multiple indices alias one slot).
    pub fn has_internal_overlap(&self) -> bool {
        // An empty array has no elements to alias, whatever its strides, nor have empty elements.
        !self.is_empty()
            && self.dtype.size() > 0
            && self
                .shape()
                .iter()
                .zip(self.strides())
                .any(|(&n, &s)| n > 1 && s == 0)
    }

    /// Allocates a new array of `dtype` and `shape`, laid out in NumPy's `"K"` memory order
    /// derived from `inputs`, falling back to C order when there are no compatible inputs.
    pub fn alloc_k_order(dtype: DType, shape: &[usize], inputs: &[&Array]) -> Result<Self> {
        Self::alloc_k(dtype, shape, inputs, Fill::Zeros)
    }

    /// [`Array::alloc_k_order`] whose elements hold nothing yet, for a result about to be
    /// written in full.
    ///
    /// # Safety
    /// Every element must be written before any is read or the array is shared.
    pub(crate) unsafe fn alloc_k_order_uninit(
        dtype: DType,
        shape: &[usize],
        inputs: &[&Array],
    ) -> Result<Self> {
        Self::alloc_k(dtype, shape, inputs, Fill::Uninit)
    }

    fn alloc_k(dtype: DType, shape: &[usize], inputs: &[&Array], fill: Fill) -> Result<Self> {
        let ndim = shape.len();
        if ndim <= 1 || shape.contains(&0) {
            return Self::alloc(dtype, shape, Order::C, fill);
        }
        let mut strides = Vec::with_capacity(inputs.len());
        for inp in inputs {
            if let Ok(mut bs) = crate::layout::broadcast_strides(inp.shape(), inp.strides(), shape)
            {
                for (ax, &d) in shape.iter().enumerate() {
                    if d == 1 {
                        bs[ax] = 0;
                    }
                }
                strides.push(bs);
            }
        }
        if strides.is_empty() {
            return Self::alloc(dtype, shape, Order::C, fill);
        }
        let stride_refs: Vec<&[isize]> = strides.iter().map(|s| s.as_slice()).collect();
        let order = crate::layout::axis_order(ndim, &stride_refs)?;
        let mut laid = crate::layout::Dims::filled(ndim, 0)?;
        let mut back = crate::layout::Dims::filled(ndim, 0)?;
        for (i, &ax) in order.iter().enumerate() {
            laid[i] = shape[ax];
            back[ax] = i;
        }
        Self::alloc(dtype, &laid, Order::C, fill)?.permute(&back)
    }

    /// Contiguous read-only slice when `T` matches `dtype` and the array is C-contiguous.
    ///
    /// Callers must not mutate aliasing views while holding the returned slice.
    pub fn as_slice<T: Item>(&self) -> Option<&[T]> {
        if self.dtype != T::DTYPE || !self.is_c_contiguous() {
            return None;
        }
        let n = self.len();
        if n == 0 {
            return Some(&[]);
        }
        // SAFETY: `self.dtype == T::DTYPE`, layout is C-contiguous, and bounds/alignment were checked.
        Some(unsafe { std::slice::from_raw_parts(self.as_ptr().cast::<T>(), n) })
    }

    /// Strided zero-copy view `delta` bytes from `self`'s base element.
    pub fn view(&self, delta: isize, shape: &[usize], strides: &[isize]) -> Result<Self> {
        self.view_at(delta, Layout::new(shape, strides)?)
    }

    /// [`Array::view`] with a layout.
    pub(crate) fn view_at(&self, delta: isize, layout: Layout) -> Result<Self> {
        let offset = (self.offset as isize)
            .checked_add(delta)
            .ok_or(Error::InvalidValue)?;
        let offset = usize::try_from(offset).map_err(|_| Error::InvalidValue)?;
        let storage = self.storage.clone();
        Self::with_layout(storage, offset, self.dtype, layout, self.writeable)
    }

    /// Reinterpret this view's bytes as `dtype` with modified shape/strides.
    pub fn view_with_dtype(
        &self,
        dtype: DType,
        delta: isize,
        shape: &[usize],
        strides: &[isize],
    ) -> Result<Self> {
        // Elements that name strings are not bytes to be read as something else, nor the reverse.
        if self.dtype.is_vstring() != dtype.is_vstring() {
            return Err(Error::dtype(
                "Cannot change data-type for array of references.",
            ));
        }
        let offset = (self.offset as isize)
            .checked_add(delta)
            .ok_or(Error::InvalidValue)?;
        let offset = usize::try_from(offset).map_err(|_| Error::InvalidValue)?;
        Self::new(
            self.storage.clone(),
            offset,
            dtype,
            shape,
            strides,
            self.writeable,
        )
    }

    /// The same bytes seen as `dtype` (`ndarray.view(dtype)`). With another item size the last
    /// axis must be contiguous; its length is rescaled, as in NumPy.
    pub fn view_as(&self, dtype: DType) -> Result<Self> {
        // `V` is as wide as the elements.
        let dtype = match dtype {
            DType::Opaque { size: 0, .. } => DType::opaque(self.dtype.size(), 1)?,
            d => d,
        };
        let (old, new) = (self.dtype.size(), dtype.size());
        if old == new {
            return self.view_with_dtype(dtype, 0, self.shape(), self.strides());
        }
        let n = self.ndim();
        let last = n.checked_sub(1).ok_or(Error::InvalidValue)?;
        let bytes = self.shape()[last] * old;
        // The strides of an empty array say nothing about where its elements are.
        let apart = !self.is_empty() && self.strides()[last] != old as isize;
        if (self.shape()[last] > 1 && apart) || old == 0 {
            return Err(Error::InvalidValue);
        }
        if new < old && (new == 0 || !old.is_multiple_of(new)) {
            return Err(Error::value(
                "When changing to a smaller dtype, its size must be a divisor of the size of \
                 original dtype",
            ));
        }
        if !bytes.is_multiple_of(new) {
            return Err(Error::value(
                "When changing to a larger dtype, its size must be a divisor of the total size in \
                 bytes of the last axis of the array.",
            ));
        }
        let mut shape = self.shape().to_vec();
        let mut strides = self.strides().to_vec();
        shape[last] = bytes / new;
        strides[last] = new as isize;
        self.view_with_dtype(dtype, 0, &shape, &strides)
    }

    /// Permute axes in place without copying.
    pub fn permute(&self, perm: &[usize]) -> Result<Self> {
        let n = self.ndim();
        let mut seen = [false; crate::layout::MAX_NDIM];
        if perm.len() != n
            || perm
                .iter()
                .any(|&p| p >= n || std::mem::replace(&mut seen[p], true))
        {
            return Err(Error::NotAPermutation);
        }
        let mut shape = crate::layout::Dims::filled(n, 0)?;
        let mut strides = crate::layout::Strides::filled(n, 0)?;
        for (i, &p) in perm.iter().enumerate() {
            shape[i] = self.shape()[p];
            strides[i] = self.strides()[p];
        }
        self.view(0, &shape, &strides)
    }

    /// Full axis reversal transpose without copying.
    pub fn t(&self) -> Self {
        let n = self.ndim();
        let mut perm = crate::layout::Dims::filled(n, 0).expect("an array has few enough axes");
        for (i, p) in perm.iter_mut().enumerate() {
            *p = n - 1 - i;
        }
        self.permute(&perm).expect("a reversal is a permutation")
    }

    /// Matrix transpose (swapping the last two axes) without copying.
    pub fn m_t(&self) -> Result<Self> {
        let n = self.ndim();
        if n < 2 {
            return Err(Error::InvalidValue);
        }
        let mut perm: Vec<_> = (0..n).collect();
        perm.swap(n - 2, n - 1);
        self.permute(&perm)
    }

    /// Slice along `axis`: elements `start, start + step, ...`, `len` of them.
    pub fn slice(&self, axis: usize, start: usize, step: isize, len: usize) -> Result<Self> {
        if axis >= self.ndim() {
            return Err(Error::AxisOutOfRange {
                axis,
                ndim: self.ndim(),
            });
        }
        let n = self.shape()[axis];
        let last = len
            .checked_sub(1)
            .map(|k| start as isize + k as isize * step);
        if len > 0 && (start >= n || last.is_none_or(|l| l < 0 || l >= n as isize)) {
            return Err(Error::IndexOutOfRange {
                index: last.unwrap_or(start as isize),
                axis,
                len: n,
            });
        }
        let mut shape = self.shape().to_vec();
        let mut strides = self.strides().to_vec();
        shape[axis] = len;
        strides[axis] *= step;
        let delta = if len > 0 {
            start as isize * self.strides()[axis]
        } else {
            0
        };
        self.view(delta, &shape, &strides)
    }

    /// Zero-copy reshape when C-contiguous; `None` if a copy would be needed.
    pub fn reshape(&self, shape: &[usize]) -> Option<Self> {
        if checked_count(shape)? != self.len() || !self.is_c_contiguous() {
            return None;
        }
        let strides = contiguous_strides(shape, self.dtype.size(), Order::C).ok()?;
        self.view(0, shape, &strides).ok()
    }

    /// Broadcast view onto `shape` without copying.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        if self.ndim() > shape.len() {
            return Err(Error::value(
                "input operand has more dimensions than allowed by the axis remapping",
            ));
        }
        let strides = crate::layout::broadcast_strides(self.shape(), self.strides(), shape)?;
        self.view(0, shape, &strides)
    }

    /// Reads the scalar at `index`.
    pub fn get_scalar(&self, index: &[usize]) -> Result<Scalar> {
        let off = self.layout.offset_of(index)?;
        // SAFETY: `offset_of` validated rank and bounds inside `self`'s checked `Storage`.
        unsafe { Scalar::read_from(self.dtype, self.as_ptr().offset(off)) }
    }

    /// Writes `value` (checked cast) at `index`.
    ///
    /// Writing needs the memory to itself, so a slice of it cannot change under its reader:
    ///
    /// ```compile_fail,E0502
    /// use numers::{Array, Scalar};
    ///
    /// let mut a = Array::from_vec(vec![1.0_f64, 2.0], &[2])?;
    /// let first: &f64 = &a.as_slice::<f64>().unwrap()[0];
    /// a.set_scalar(&[0], Scalar::F64(9.0))?;
    /// println!("{first}");
    /// # Ok::<(), numers::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Shared`] while another array or an export uses the memory; see [`Array::writer`].
    pub fn set_scalar(&mut self, index: &[usize], value: Scalar) -> Result<()> {
        self.writer()?.set_scalar(index, value)
    }

    pub(crate) fn write_scalar(&self, index: &[usize], value: Scalar) -> Result<()> {
        if !self.writeable {
            return Err(Error::ReadOnly);
        }
        let off = self.layout.offset_of(index)?;
        if !self.dtype.is_native() {
            let v = Array::from_scalar(value.cast_checked(self.dtype.native())?)?;
            return crate::kernels::shape::copy_into(
                &v.in_order_of(self.dtype)?,
                &self.view(off, &[], &[])?,
            );
        }
        let val = value.cast_checked(self.dtype)?;
        // SAFETY: `self.writeable` and `offset_of` bounds validated.
        unsafe { val.write_to(self.as_ptr().offset(off)) };
        Ok(())
    }

    /// Reads element at flat C-order index `flat`.
    pub fn item_flat(&self, flat: usize) -> Result<Scalar> {
        let total = self.len();
        if flat >= total {
            return Err(Error::IndexOutOfRange {
                index: flat as isize,
                axis: 0,
                len: total,
            });
        }
        let mut rem = flat;
        let mut off = 0isize;
        for (&dim, &st) in self.shape().iter().zip(self.strides()).rev() {
            let coord = rem % dim;
            rem /= dim;
            off += coord as isize * st;
        }
        // SAFETY: `off` sums valid coordinate strides within `self`.
        unsafe { Scalar::read_from(self.dtype, self.as_ptr().offset(off)) }
    }

    /// Typed read-only pointer and element strides (`None` on dtype mismatch).
    pub fn as_raw<T: Item>(&self) -> Option<(*const T, Strides)> {
        (self.dtype == T::DTYPE)
            .then(|| (self.as_ptr().cast_const().cast(), self.element_strides()))
    }

    /// Typed writable pointer and element strides (`None` on dtype mismatch or read-only).
    pub fn as_raw_mut<T: Item>(&self) -> Option<(*mut T, Strides)> {
        let (ptr, strides) = self.as_raw::<T>()?;
        self.writeable.then_some((ptr.cast_mut(), strides))
    }

    /// Copies elements into a row-major `Vec<T>`.
    pub fn to_vec<T: Item>(&self) -> Option<Vec<T>> {
        self.values().ok()
    }

    /// [`Array::to_vec`] that says why it failed.
    pub(crate) fn values<T: Item>(&self) -> Result<Vec<T>> {
        if self.dtype != T::DTYPE {
            return Err(Error::InvalidValue);
        }
        if let Some(s) = self.as_slice::<T>() {
            crate::memory::fits::<T>(s.len())?;
            return Ok(s.to_vec());
        }
        let copy = self.try_copy(Order::C)?;
        let n = copy.len();
        crate::memory::fits::<T>(n)?;
        // SAFETY: `copy` holds `n` contiguous aligned `T` elements.
        Ok(unsafe { std::slice::from_raw_parts(copy.as_ptr().cast::<T>(), n).to_vec() })
    }

    /// Text without width as its copies hold it, one character wide; any other array as it is.
    pub(crate) fn with_width(&self) -> Result<Array> {
        match self.dtype.allocated() == self.dtype {
            true => Ok(self.clone()),
            false => Array::zeros(self.dtype, self.shape(), Order::C),
        }
    }

    /// Copies elements into a fresh storage laid out in `order`.
    ///
    /// # Panics
    /// If there is no memory for the copy; [`Array::try_copy`] reports that instead.
    pub fn copy(&self, order: Order) -> Self {
        self.try_copy(order).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Array::copy`], or [`Error::Memory`] if there is no memory for it.
    pub fn try_copy(&self, order: Order) -> Result<Self> {
        // SAFETY: the loop below writes every element.
        let out = unsafe { Self::uninit(self.dtype, self.shape(), order)? };
        if self.itemsize() == 0 {
            return Ok(out); // text without width becomes one character wide, all zeros
        }
        crate::vstring::adopt(&out, self);
        let whole = match order {
            Order::C => self.is_c_contiguous(),
            Order::F => self.is_f_contiguous(),
        };
        if whole {
            let n = out.nbytes();
            // SAFETY: both hold `n` bytes without gaps in the same order, `out` in new memory.
            unsafe { out.as_ptr().copy_from_nonoverlapping(self.as_ptr(), n) };
            return Ok(out);
        }
        let copy_fn = match order {
            Order::C => crate::kernels::shape::copy_strided_c,
            Order::F => crate::kernels::shape::copy_strided_f,
        };
        // SAFETY: `Array::new` verified bounds/alignment of `self`; `out` is contiguous and newly allocated.
        unsafe {
            copy_fn(
                self.shape(),
                self.as_ptr(),
                self.strides(),
                out.as_ptr(),
                self.dtype.size(),
            )
        };
        Ok(out)
    }

    /// Copies elements according to NumPy's `C`/`F`/`A`/`K` `CopyOrder`.
    ///
    /// # Panics
    /// If there is no memory for the copy; [`Array::try_copy_with`] reports that instead.
    pub fn copy_with(&self, order: CopyOrder) -> Self {
        self.try_copy_with(order).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Array::copy_with`], or [`Error::Memory`] if there is no memory for it.
    pub fn try_copy_with(&self, order: CopyOrder) -> Result<Self> {
        match order {
            CopyOrder::C => self.try_copy(Order::C),
            CopyOrder::F => self.try_copy(Order::F),
            CopyOrder::A => {
                if self.is_f_contiguous() && !self.is_c_contiguous() {
                    self.try_copy(Order::F)
                } else {
                    self.try_copy(Order::C)
                }
            }
            CopyOrder::K => {
                let n = self.ndim();
                if n <= 1 || self.is_c_contiguous() {
                    return self.try_copy(Order::C);
                }
                if self.is_f_contiguous() {
                    return self.try_copy(Order::F);
                }
                let axes = crate::layout::axis_order(n, &[self.strides()]).expect("same ndim");
                let src = self.permute(&axes).expect("axes is a permutation");
                let out = src.try_copy(Order::C)?;
                let mut back = vec![0; n];
                for (i, &ax) in axes.iter().enumerate() {
                    back[ax] = i;
                }
                Ok(out.permute(&back).expect("inverse permutation"))
            }
        }
    }

    /// [`Array::element_bytes`], failing if there is no memory for the list: a view can repeat
    /// few bytes many times.
    pub fn try_element_bytes(&self) -> Result<Vec<&[u8]>> {
        crate::memory::fits::<&[u8]>(self.len())?;
        Ok(self.element_bytes())
    }

    /// The bytes of each element in row-major order, whatever the dtype.
    ///
    /// Callers must not change the elements through other views while they hold the slices.
    ///
    /// # Panics
    /// If there is no memory for the list; [`Array::try_element_bytes`] reports that instead.
    pub fn element_bytes(&self) -> Vec<&[u8]> {
        if self.is_empty() {
            return Vec::new();
        }
        let (base, size) = (self.as_ptr().cast_const(), self.dtype.size());
        // SAFETY: `Array::new` checked that every element, all `size` bytes, lies in the storage,
        // which `self` keeps alive for the lifetime of the slices.
        let bytes = |off| unsafe { std::slice::from_raw_parts(base.offset(off), size) };
        if self.ndim() == 0 {
            return vec![bytes(0)];
        }
        let (shape, strides) = (self.shape(), self.strides());
        let last = shape.len() - 1;
        let mut out = Vec::with_capacity(self.len());
        crate::kernels::walk::lines(shape, [strides], |_, at| {
            out.extend((0..shape[last] as isize).map(|i| bytes(at[0] + i * strides[last])));
        });
        out
    }

    /// A row-major array of `dtype` and `shape` with these `bytes`, an element after another.
    ///
    /// ```
    /// use numers::{Array, DType};
    ///
    /// let a = Array::from_bytes(DType::Bytes(2), &[2], b"hiyo")?;
    /// assert_eq!(a.element_bytes(), [b"hi", b"yo"]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn from_bytes(dtype: DType, shape: &[usize], bytes: &[u8]) -> Result<Self> {
        if dtype.is_vstring() {
            return Err(Error::value(
                "cannot create an OBJECT array from memory buffer",
            ));
        }
        let storage = checked_count(shape)
            .and_then(|n| n.checked_mul(dtype.size()))
            .filter(|&n| n == bytes.len())
            .ok_or(Error::LengthMismatch {
                data: bytes.len(),
                shape: checked_count(shape)
                    .unwrap_or(usize::MAX)
                    .saturating_mul(dtype.size()),
            })
            .and_then(Storage::try_zeroed)?;
        // SAFETY: the storage is new and has exactly `bytes.len()` bytes; any bytes are an element
        // of any dtype (`RawBool` included).
        unsafe {
            storage
                .as_ptr()
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
        let strides = contiguous_strides(shape, dtype.size(), Order::C)?;
        Self::new(Arc::new(storage), 0, dtype, shape, &strides, true)
    }

    /// Exclusive mutable contiguous slice when uniquely owned, not exported, and C-contiguous.
    pub fn as_mut_slice<T: Item>(&mut self) -> Option<&mut [T]> {
        if self.dtype != T::DTYPE || !self.writeable || !self.is_c_contiguous() {
            return None;
        }
        let n = self.len();
        let storage = Arc::get_mut(&mut self.storage)?;
        if storage.exports() > 0 {
            return None;
        }
        // SAFETY: unique mutable storage, zero exports, C-contiguous in bounds.
        Some(unsafe { std::slice::from_raw_parts_mut(storage.as_ptr().add(self.offset).cast(), n) })
    }

    fn check_dtype(&self, expected: DType) -> Result<()> {
        if self.dtype != expected {
            return Err(Error::IncompatibleDType {
                expected,
                got: self.dtype,
            });
        }
        Ok(())
    }

    fn check_write_target(&self, expected: DType) -> Result<()> {
        if !self.writeable {
            return Err(Error::ReadOnly);
        }
        if self.has_internal_overlap() {
            return Err(Error::InvalidValue);
        }
        self.check_dtype(expected)
    }

    fn move_axis_to_back(&self, ax: usize) -> Result<std::borrow::Cow<'_, Array>> {
        let ndim = self.ndim();
        if ax + 1 == ndim {
            return Ok(std::borrow::Cow::Borrowed(self));
        }
        let mut perm = crate::layout::Dims::filled(ndim, 0)?;
        let mut k = 0;
        for i in 0..ndim {
            if i != ax {
                perm[k] = i;
                k += 1;
            }
        }
        perm[k] = ax;
        Ok(std::borrow::Cow::Owned(self.permute(&perm)?))
    }

    /// Calls `f` sequentially on every element of `self`.
    pub fn for_each_strided<T: Item>(&self, mut f: impl FnMut(T)) -> Result<()> {
        self.check_dtype(T::DTYPE)?;
        if self.is_empty() {
            return Ok(());
        }
        let es = self.element_strides();
        let base = self.as_ptr().cast::<T>().cast_const();
        crate::kernels::walk::walk(self.shape(), [es.as_slice()], |at, len, step| {
            // SAFETY: `walk` yields valid aligned element offsets within `self`.
            unsafe {
                let ptr = base.offset(at[0]);
                if step[0] == 1 {
                    for i in 0..len {
                        f(*ptr.add(i));
                    }
                } else {
                    for i in 0..len as isize {
                        f(*ptr.offset(i * step[0]));
                    }
                }
            }
        });
        Ok(())
    }

    /// Calls `f` sequentially on a mutable copy of each element and writes back the updated value.
    pub fn for_each_strided_mut<T: Item>(&mut self, f: impl FnMut(&mut T)) -> Result<()> {
        self.writer()?.for_each_strided_mut(f)
    }

    pub(crate) fn update_each<T: Item>(&self, mut f: impl FnMut(&mut T)) -> Result<()> {
        if !self.writeable {
            return Err(Error::ReadOnly);
        }
        self.check_dtype(T::DTYPE)?;
        if self.is_empty() {
            return Ok(());
        }
        let es = self.element_strides();
        let base = self.as_ptr().cast::<T>();
        crate::kernels::walk::walk(self.shape(), [es.as_slice()], |at, len, step| {
            // SAFETY: `self.writeable` and `T::DTYPE` verified; reads/writes stay within `self`.
            unsafe {
                let ptr = base.offset(at[0]);
                for i in 0..len as isize {
                    let elem = ptr.offset(i * step[0]);
                    let mut val = elem.read();
                    f(&mut val);
                    elem.write(val);
                }
            }
        });
        Ok(())
    }

    /// Walks elements in row-major order, yielding each element's coordinates and [`Scalar`] value.
    pub fn for_each_scalar(&self, mut f: impl FnMut(&[usize], Scalar)) -> Result<()> {
        Scalar::zero(self.dtype)?; // an error for dtypes without scalars
        if self.is_empty() {
            return Ok(());
        }
        let base = self.as_ptr().cast_const();
        if self.ndim() == 0 {
            // SAFETY: a 0-d array has 1 valid aligned element at `base`.
            let val = unsafe { Scalar::read_from(self.dtype, base)? };
            f(&[], val);
            return Ok(());
        }
        let shape = self.shape();
        let strides = self.strides();
        let ndim = shape.len();
        let outer = ndim - 1;
        let last_len = shape[outer];
        let last_stride = strides[outer];
        let mut coord = crate::layout::Dims::filled(ndim, 0)?;
        crate::kernels::walk::lines(shape, [strides], |outer_idx, at| {
            coord[..outer].copy_from_slice(outer_idx);
            for i in 0..last_len {
                coord[outer] = i;
                let off = at[0] + i as isize * last_stride;
                // SAFETY: `lines` + inner index stay within bounds of `self`.
                let val = unsafe { Scalar::read_from(self.dtype, base.offset(off)) }
                    .expect("a dtype with scalars");
                f(&coord, val);
            }
        });
        Ok(())
    }

    /// Applies `f` elementwise to `self`, allocating the output in K-order.
    pub fn map_unary<I: Item, O: Item>(&self, f: impl Fn(I) -> O + Sync) -> Result<Array> {
        self.check_dtype(I::DTYPE)?;
        let out = Self::alloc_k_order(O::DTYPE, self.shape(), &[self])?;
        if !out.is_empty() {
            let sa = self.element_strides();
            let so = out.element_strides();
            // SAFETY: dtypes, shapes, and strides match; `out` is uniquely allocated.
            unsafe {
                crate::kernels::walk::unary(
                    self.shape(),
                    (self.as_ptr().cast::<I>(), &sa),
                    (out.as_ptr().cast::<O>(), &so),
                    f,
                );
            }
        }
        Ok(out)
    }

    /// Applies `f` elementwise from `self` into `out`, broadcasting and guarding against overlap.
    pub fn map_unary_into<I: Item, O: Item>(
        &self,
        out: ArrayMut<'_>,
        f: impl Fn(I) -> O + Sync,
    ) -> Result<()> {
        let out = out.get();
        out.check_write_target(O::DTYPE)?;
        self.check_dtype(I::DTYPE)?;
        let b_src = self.broadcast_to(out.shape())?;
        if out.is_empty() {
            return Ok(());
        }
        let src = detach_if_overlaps(&b_src, out, true)?;
        let sa = src.element_strides();
        let so = out.element_strides();
        // SAFETY: `src` is detached if it aliases `out` incompatibly; `out` has no internal overlap.
        unsafe {
            crate::kernels::walk::unary(
                out.shape(),
                (src.as_ptr().cast::<I>(), &sa),
                (out.as_ptr().cast::<O>(), &so),
                f,
            );
        }
        Ok(())
    }

    /// [`Array::map_unary_into`] that also gathers, in the same pass, the bits `flags` gives for
    /// the elements of `self`. It skips blocks in which every result is `quiet`.
    pub(crate) fn map_unary_into_flagged<I: Item, O: Item>(
        &self,
        out: &Array,
        f: impl Fn(I) -> O + Sync,
        quiet: impl Fn(O) -> bool + Sync,
        flags: impl Fn(I) -> u8 + Sync,
    ) -> Result<u8> {
        out.check_write_target(O::DTYPE)?;
        self.check_dtype(I::DTYPE)?;
        let b_src = self.broadcast_to(out.shape())?;
        if out.is_empty() {
            return Ok(0);
        }
        let src = detach_if_overlaps(&b_src, out, true)?;
        let sa = src.element_strides();
        let so = out.element_strides();
        // SAFETY: as for `map_unary_into`.
        Ok(unsafe {
            crate::kernels::walk::unary_fp(
                out.shape(),
                (src.as_ptr().cast::<I>(), &sa),
                (out.as_ptr().cast::<O>(), &so),
                f,
                None,
                quiet,
                |x, _| flags(x),
                crate::kernels::walk::GRAIN,
            )
        })
    }

    /// Applies binary `f` over broadcasted `self` and `other`, allocating the output in K-order.
    pub fn map_binary<A: Item, B: Item, O: Item>(
        &self,
        other: &Array,
        f: impl Fn(A, B) -> O + Sync,
    ) -> Result<Array> {
        self.check_dtype(A::DTYPE)?;
        other.check_dtype(B::DTYPE)?;
        let shape = crate::layout::broadcast_shapes(self.shape(), other.shape())?;
        let ba = self.broadcast_to(&shape)?;
        let bb = other.broadcast_to(&shape)?;
        let out = Self::alloc_k_order(O::DTYPE, &shape, &[&ba, &bb])?;
        if !out.is_empty() {
            let sa = ba.element_strides();
            let sb = bb.element_strides();
            let so = out.element_strides();
            // SAFETY: dtypes/shapes/strides match and `out` is freshly allocated.
            unsafe {
                crate::kernels::walk::binary(
                    &shape,
                    (ba.as_ptr().cast::<A>(), &sa),
                    (bb.as_ptr().cast::<B>(), &sb),
                    (out.as_ptr().cast::<O>(), &so),
                    f,
                );
            }
        }
        Ok(out)
    }

    /// [`Array::map_binary`], or `None` where `good(a, b, f(a, b))` is false for some elements. It is
    /// checked in the same pass, a block of results at a time.
    pub(crate) fn map_binary_checked<A: Item, B: Item, O: Item>(
        &self,
        other: &Array,
        f: impl Fn(A, B) -> O + Sync,
        good: impl Fn(A, B, O) -> bool + Sync,
    ) -> Result<Option<Array>> {
        self.check_dtype(A::DTYPE)?;
        other.check_dtype(B::DTYPE)?;
        let shape = crate::layout::broadcast_shapes(self.shape(), other.shape())?;
        let ba = self.broadcast_to(&shape)?;
        let bb = other.broadcast_to(&shape)?;
        let out = Self::alloc_k_order(O::DTYPE, &shape, &[&ba, &bb])?;
        if out.is_empty() {
            return Ok(Some(out));
        }
        let sa = ba.element_strides();
        let sb = bb.element_strides();
        let so = out.element_strides();
        // SAFETY: dtypes/shapes/strides match and `out` is freshly allocated.
        let bad = unsafe {
            crate::kernels::walk::binary_fp(
                &shape,
                (ba.as_ptr().cast::<A>(), &sa),
                (bb.as_ptr().cast::<B>(), &sb),
                (out.as_ptr().cast::<O>(), &so),
                f,
                None,
                |_| false,
                &good,
                |a, b, o| u8::from(!good(a, b, o)),
                crate::kernels::walk::GRAIN,
            )
        };
        Ok((bad == 0).then_some(out))
    }

    /// Applies binary `f` from `self` and `other` into `out`, broadcasting and guarding overlap.
    pub fn map_binary_into<A: Item, B: Item, O: Item>(
        &self,
        other: &Array,
        out: ArrayMut<'_>,
        f: impl Fn(A, B) -> O + Sync,
    ) -> Result<()> {
        let out = out.get();
        out.check_write_target(O::DTYPE)?;
        self.check_dtype(A::DTYPE)?;
        other.check_dtype(B::DTYPE)?;
        let ba = self.broadcast_to(out.shape())?;
        let bb = other.broadcast_to(out.shape())?;
        if out.is_empty() {
            return Ok(());
        }
        let a_src = detach_if_overlaps(&ba, out, true)?;
        let b_src = detach_if_overlaps(&bb, out, false)?;
        let sa = a_src.element_strides();
        let sb = b_src.element_strides();
        let so = out.element_strides();
        // SAFETY: `a_src` aliases `out` only with matching layout/dtype; `b_src` never aliases `out`.
        unsafe {
            crate::kernels::walk::binary(
                out.shape(),
                (a_src.as_ptr().cast::<A>(), &sa),
                (b_src.as_ptr().cast::<B>(), &sb),
                (out.as_ptr().cast::<O>(), &so),
                f,
            );
        }
        Ok(())
    }

    /// Applies ternary `f` over broadcasted `self`, `b`, `c`, allocating output in K-order.
    pub fn map_ternary<A: Item, B: Item, C: Item, O: Item>(
        &self,
        b: &Array,
        c: &Array,
        f: impl Fn(A, B, C) -> O + Sync,
    ) -> Result<Array> {
        self.check_dtype(A::DTYPE)?;
        b.check_dtype(B::DTYPE)?;
        c.check_dtype(C::DTYPE)?;
        let shape = crate::layout::broadcast_many(&[self.shape(), b.shape(), c.shape()])?;
        let ba = self.broadcast_to(&shape)?;
        let bb = b.broadcast_to(&shape)?;
        let bc = c.broadcast_to(&shape)?;
        let out = Self::alloc_k_order(O::DTYPE, &shape, &[&ba, &bb, &bc])?;
        if !out.is_empty() {
            let sa = ba.element_strides();
            let sb = bb.element_strides();
            let sc = bc.element_strides();
            let so = out.element_strides();
            // SAFETY: dtypes/shapes/strides match and `out` is freshly allocated.
            unsafe {
                crate::kernels::walk::ternary(
                    &shape,
                    (ba.as_ptr().cast::<A>(), &sa),
                    (bb.as_ptr().cast::<B>(), &sb),
                    (bc.as_ptr().cast::<C>(), &sc),
                    (out.as_ptr().cast::<O>(), &so),
                    f,
                );
            }
        }
        Ok(out)
    }

    /// Applies ternary `f` from `self`, `b`, `c` into `out`, broadcasting and guarding overlap.
    pub fn map_ternary_into<A: Item, B: Item, C: Item, O: Item>(
        &self,
        b: &Array,
        c: &Array,
        out: ArrayMut<'_>,
        f: impl Fn(A, B, C) -> O + Sync,
    ) -> Result<()> {
        let out = out.get();
        out.check_write_target(O::DTYPE)?;
        self.check_dtype(A::DTYPE)?;
        b.check_dtype(B::DTYPE)?;
        c.check_dtype(C::DTYPE)?;
        let ba = self.broadcast_to(out.shape())?;
        let bb = b.broadcast_to(out.shape())?;
        let bc = c.broadcast_to(out.shape())?;
        if out.is_empty() {
            return Ok(());
        }
        let a_src = detach_if_overlaps(&ba, out, false)?;
        let b_src = detach_if_overlaps(&bb, out, false)?;
        let c_src = detach_if_overlaps(&bc, out, false)?;
        let sa = a_src.element_strides();
        let sb = b_src.element_strides();
        let sc = c_src.element_strides();
        let so = out.element_strides();
        // SAFETY: any input overlapping `out` was detached to a fresh buffer; `out` has no internal overlap.
        unsafe {
            crate::kernels::walk::ternary(
                out.shape(),
                (a_src.as_ptr().cast::<A>(), &sa),
                (b_src.as_ptr().cast::<B>(), &sb),
                (c_src.as_ptr().cast::<C>(), &sc),
                (out.as_ptr().cast::<O>(), &so),
                f,
            );
        }
        Ok(())
    }

    /// Visits every 1-D lane along `axis` with its outer coordinates, zero-copy when stride-1.
    pub fn for_each_row<T: Item>(
        &self,
        axis: isize,
        mut f: impl FnMut(&[usize], &[T]),
    ) -> Result<()> {
        self.check_dtype(T::DTYPE)?;
        let ax = crate::layout::resolve_axis(axis, self.ndim())?;
        if self.is_empty() {
            return Ok(());
        }
        let view = self.move_axis_to_back(ax)?;
        let shape = view.shape();
        let es = view.element_strides();
        let row_len = shape[shape.len() - 1];
        let inner_step = es[es.len() - 1];
        let base = view.as_ptr().cast::<T>().cast_const();
        let mut scratch = crate::memory::room(if inner_step == 1 { 0 } else { row_len })?;
        crate::kernels::walk::lines(shape, [&es], |idx, at| {
            // SAFETY: `lines` yields valid lane starts within `view`.
            unsafe {
                let ptr = base.offset(at[0]);
                if inner_step == 1 {
                    f(idx, std::slice::from_raw_parts(ptr, row_len));
                } else {
                    scratch.clear();
                    for i in 0..row_len as isize {
                        scratch.push(*ptr.offset(i * inner_step));
                    }
                    f(idx, &scratch);
                }
            }
        });
        Ok(())
    }

    /// Mutably visits every 1-D lane along `axis` with its outer coordinates, zero-copy when stride-1.
    pub fn for_each_row_mut<T: Item>(
        &mut self,
        axis: isize,
        f: impl FnMut(&[usize], &mut [T]),
    ) -> Result<()> {
        self.writer()?.for_each_row_mut(axis, f)
    }

    pub(crate) fn update_rows<T: Item>(
        &self,
        axis: isize,
        mut f: impl FnMut(&[usize], &mut [T]),
    ) -> Result<()> {
        self.check_write_target(T::DTYPE)?;
        let ax = crate::layout::resolve_axis(axis, self.ndim())?;
        if self.is_empty() {
            return Ok(());
        }
        let view = self.move_axis_to_back(ax)?;
        let shape = view.shape();
        let es = view.element_strides();
        let row_len = shape[shape.len() - 1];
        let inner_step = es[es.len() - 1];
        let base = view.as_ptr().cast::<T>();
        let mut scratch = crate::memory::room(if inner_step == 1 { 0 } else { row_len })?;
        crate::kernels::walk::lines(shape, [&es], |idx, at| {
            // SAFETY: `writeable`, non-overlapping (`!has_internal_overlap()`), valid bounds.
            unsafe {
                let ptr = base.offset(at[0]);
                if inner_step == 1 {
                    f(idx, std::slice::from_raw_parts_mut(ptr, row_len));
                } else {
                    scratch.clear();
                    for i in 0..row_len as isize {
                        scratch.push(*ptr.offset(i * inner_step));
                    }
                    f(idx, &mut scratch);
                    for (i, &val) in scratch.iter().enumerate() {
                        ptr.offset(i as isize * inner_step).write(val);
                    }
                }
            }
        });
        Ok(())
    }
    /// Runs `f` on every 1-D lane along `axis`: the lane of `self` as `&[I]` and the lane of
    /// `out` at the same outer index as `&mut [O]`. Lane lengths may differ; all other axes must
    /// match. Strided lanes go through buffers. Lanes run in parallel, in pieces of at least
    /// `(1 << 15) / lane_work` lanes, each piece with its own state from `init` (scratch space).
    pub fn zip_lanes_into<I: Item, O: Item, S>(
        &self,
        out: ArrayMut<'_>,
        axis: usize,
        lane_work: usize,
        init: impl Fn() -> S + Sync,
        f: impl Fn(&mut S, &[I], &mut [O]) + Sync,
    ) -> Result<()> {
        self.zip_lanes_dyn(out, axis, lane_work, &init, &f)
    }

    /// The body of [`Array::zip_lanes_into`], compiled once for each combination of types: `f` does
    /// a whole lane a call, so calling it through a pointer costs next to nothing.
    #[allow(clippy::type_complexity)]
    fn zip_lanes_dyn<I: Item, O: Item, S>(
        &self,
        out: ArrayMut<'_>,
        axis: usize,
        lane_work: usize,
        init: &(dyn Fn() -> S + Sync),
        f: &(dyn Fn(&mut S, &[I], &mut [O]) + Sync),
    ) -> Result<()> {
        let out = out.get();
        out.check_write_target(O::DTYPE)?;
        self.check_dtype(I::DTYPE)?;
        let nd = out.ndim();
        if axis >= nd {
            return Err(Error::AxisOutOfRange { axis, ndim: nd });
        }
        if self.ndim() != nd || (0..nd).any(|d| d != axis && self.shape()[d] != out.shape()[d]) {
            return Err(Error::ShapeMismatch);
        }
        if out.is_empty() {
            return Ok(());
        }
        let src = detach_if_overlaps(self, out, false)?;
        let src = src.move_axis_to_back(axis)?;
        let dst = out.move_axis_to_back(axis)?;
        let outer = &dst.shape()[..nd - 1];
        let (in_len, out_len) = (src.shape()[nd - 1], dst.shape()[nd - 1]);
        let (si, so) = (src.element_strides(), dst.element_strides());
        let (in_step, out_step) = (si[nd - 1], so[nd - 1]);
        let (in_base, out_base) = (src.as_ptr() as usize, dst.as_ptr() as usize);
        let run = |from: usize, to: usize| {
            let mut state = init();
            let mut ibuf: Vec<I> = Vec::with_capacity(if in_step == 1 { 0 } else { in_len });
            let mut obuf: Vec<O> = Vec::with_capacity(if out_step == 1 { 0 } else { out_len });
            for lane in from..to {
                let (mut rem, mut io, mut oo) = (lane, 0isize, 0isize);
                for d in (0..nd - 1).rev() {
                    let c = (rem % outer[d]) as isize;
                    rem /= outer[d];
                    io += c * si[d];
                    oo += c * so[d];
                }
                // SAFETY: `lane < out.len() / out_len`, so `io`/`oo` and every `i < in_len`/
                // `i < out_len` step from them address elements of `src`/`dst`, whose dtypes
                // were checked. Calls run on several threads only when the elements of `dst`
                // are distinct, so their lanes are disjoint; `src` was detached if it could overlap `dst`, so it is only read.
                unsafe {
                    let input: &[I] = if in_len == 0 {
                        &[]
                    } else {
                        let ip = (in_base as *const I).offset(io);
                        if in_step == 1 {
                            std::slice::from_raw_parts(ip, in_len)
                        } else {
                            ibuf.clear();
                            ibuf.extend((0..in_len as isize).map(|i| *ip.offset(i * in_step)));
                            &ibuf
                        }
                    };
                    let op = (out_base as *mut O).offset(oo);
                    if out_step == 1 {
                        f(
                            &mut state,
                            input,
                            std::slice::from_raw_parts_mut(op, out_len),
                        );
                    } else {
                        obuf.clear();
                        obuf.extend((0..out_len as isize).map(|i| *op.offset(i * out_step)));
                        f(&mut state, input, &mut obuf);
                        for (i, &v) in obuf.iter().enumerate() {
                            op.offset(i as isize * out_step).write(v);
                        }
                    }
                }
            }
        };
        // The threads cannot report a failure to make their buffers.
        crate::memory::fits::<I>(if in_step == 1 { 0 } else { in_len })?;
        crate::memory::fits::<O>(if out_step == 1 { 0 } else { out_len })?;
        let apart = crate::layout::elements_distinct(
            1,
            dst.shape().iter().copied().zip(so.iter().copied()),
        );
        // Lanes that share elements are written one after another, on this thread.
        let grain = match apart {
            true => ((1usize << 15) / lane_work.max(1)).max(1),
            false => out.len() / out_len,
        };
        // SAFETY: `run` only reads shared data and writes disjoint lanes (see above); `init` and
        // `f` are `Sync`, and `I`/`O` are `Send + Sync`.
        unsafe { crate::kernels::par::pieces(out.len() / out_len, grain, run) };
        Ok(())
    }
}

fn detach_if_overlaps<'a>(
    src: &'a Array,
    out: &Array,
    allow_same_layout: bool,
) -> Result<std::borrow::Cow<'a, Array>> {
    let safe_alias = allow_same_layout && src.dtype == out.dtype && out.same_layout(src);
    Ok(if out.may_overlap(src) && !safe_alias {
        std::borrow::Cow::Owned(src.try_copy(Order::C)?)
    } else {
        std::borrow::Cow::Borrowed(src)
    })
}

fn check_bounds(storage: &Storage, offset: usize, dtype: DType, layout: &Layout) -> Result<()> {
    let bad = Err(Error::InvalidValue);
    let size = dtype.size();
    let (align, unit) = (dtype.align().max(1), dtype.stride_unit());
    if offset > storage.len() {
        return bad;
    }
    let start = (storage.as_ptr() as usize).wrapping_add(offset);
    if !start.is_multiple_of(align) {
        return Err(Error::value(
            "the memory is not aligned for the dtype; copy the bytes first",
        ));
    }
    // NumPy's "array is too big" rule, zero strides and empty arrays included. It also keeps every
    // axis and `len()` within `isize`, which the reach below and the kernels rely on.
    let nonzero = layout.shape().iter().filter(|&&n| n != 0);
    if nonzero
        .copied()
        .try_fold(size.max(1), usize::checked_mul)
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return bad;
    }
    if layout.is_empty() {
        return Ok(());
    }
    let (mut low, mut high) = (offset as isize, offset as isize);
    for (&n, &s) in layout.shape().iter().zip(layout.strides()) {
        if n > 1 && s % unit as isize != 0 {
            return bad;
        }
        let reach = s.checked_mul(n as isize - 1).ok_or(Error::InvalidValue)?;
        if reach < 0 {
            low = low.checked_add(reach).ok_or(Error::InvalidValue)?;
        } else {
            high = high.checked_add(reach).ok_or(Error::InvalidValue)?;
        }
    }
    let end = high.checked_add(size as isize).ok_or(Error::InvalidValue)?;
    if low < 0 || end as usize > storage.len() {
        return bad;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arange(n: usize) -> Array {
        Array::from_vec((0..n as i64).collect::<Vec<_>>(), &[n]).unwrap()
    }

    #[test]
    fn views_share_and_outlive() {
        let a = arange(12).reshape(&[3, 4]).unwrap();
        let col = a.slice(1, 1, 2, 2).unwrap();
        drop(a);
        assert_eq!(col.shape(), &[3, 2]);
        assert_eq!(col.to_vec::<i64>().unwrap(), [1, 3, 5, 7, 9, 11]);
        assert!(!col.is_c_contiguous());
        let t = col.t();
        assert_eq!(t.to_vec::<i64>().unwrap(), [1, 5, 9, 3, 7, 11]);
    }

    #[test]
    fn safe_writes_need_the_only_owner() {
        let mut a = arange(3);
        a.set_scalar(&[0], Scalar::I64(7)).unwrap();
        let view = a.slice(0, 0, 1, 2).unwrap();
        assert_eq!(a.writer().unwrap_err(), Error::Shared);
        let nine = a.set_scalar(&[0], Scalar::I64(9));
        assert_eq!(nine.unwrap_err(), Error::Shared);
        // SAFETY: a single thread, and no element is borrowed during the write.
        unsafe { a.writer_shared() }
            .set_scalar(&[0], Scalar::I64(9))
            .unwrap();
        assert_eq!(view.to_vec::<i64>().unwrap(), [9, 1]);
        drop(view);
        a.writer().unwrap();
    }

    #[test]
    fn reversed_slices() {
        let a = arange(5);
        let r = a.slice(0, 4, -1, 5).unwrap();
        assert_eq!(r.to_vec::<i64>().unwrap(), [4, 3, 2, 1, 0]);
        let r2 = r.slice(0, 3, -2, 2).unwrap();
        assert_eq!(r2.to_vec::<i64>().unwrap(), [1, 3]);
        assert!(r.slice(0, 1, -2, 2).is_err());
    }

    #[test]
    fn nothing_out_of_bounds() {
        let a = arange(6);
        assert!(a.slice(0, 2, 1, 5).is_err());
        assert!(a.slice(0, 0, -1, 2).is_err());
        assert!(a.view(8, &[6], &[8]).is_err());
        assert!(a.view(0, &[2, 3], &[24, 8]).is_ok());
        assert!(a.view(0, &[2, 4], &[24, 8]).is_err());
        assert!(a.view(-8, &[1], &[8]).is_err());
        assert!(a.view(4, &[1], &[8]).is_err());
        assert!(a.view(0, &[3], &[isize::MAX]).is_err());
        assert!(a.view(48, &[0], &[8]).is_ok());
        // Too big, like `np.broadcast_to(np.int64(1), 2**63 - 1)`, even when empty.
        assert!(a.view(0, &[usize::MAX / 16], &[0]).is_ok());
        assert!(a.view(0, &[usize::MAX / 8], &[0]).is_err());
        assert!(a.view(0, &[1 << 62, 1 << 62], &[0, 0]).is_err());
        assert!(a.view(0, &[0, 1 << 62], &[0, 0]).is_err());
        assert!(a.view(40, &[usize::MAX], &[-8]).is_err());
    }

    #[test]
    fn zeros_ones_full_and_orders() {
        let f = Array::zeros(DType::F32, &[2, 3], Order::F).unwrap();
        assert_eq!(f.strides(), &[4, 8]);
        assert!(f.is_f_contiguous() && !f.is_c_contiguous());
        assert_eq!(f.to_vec::<f32>().unwrap(), [0.0; 6]);
        let o = Array::ones(DType::I32, &[2, 2], Order::C).unwrap();
        assert_eq!(o.to_vec::<i32>().unwrap(), [1, 1, 1, 1]);
        let fl = Array::full(DType::F64, &[2], Scalar::F64(3.5), Order::C).unwrap();
        assert_eq!(fl.to_vec::<f64>().unwrap(), [3.5, 3.5]);
        let s = Array::from_scalar(Scalar::U16(42)).unwrap();
        assert_eq!(s.ndim(), 0);
        assert_eq!(s.get_scalar(&[]).unwrap(), Scalar::U16(42));
    }

    #[test]
    fn writes_and_scalar_indexing() {
        let mut a = Array::from_vec(vec![1.0f64, 2.0, 3.0], &[3]).unwrap();
        a.as_mut_slice::<f64>().unwrap()[1] = 20.0;
        let view = a.clone();
        assert!(a.as_mut_slice::<f64>().is_none());
        drop(view);
        a.set_scalar(&[2], Scalar::I64(30)).unwrap();
        assert_eq!(a.item_flat(2).unwrap(), Scalar::F64(30.0));
        a.set_read_only();
        assert_eq!(
            a.set_scalar(&[0], Scalar::F64(1.0)).unwrap_err(),
            Error::ReadOnly
        );
    }

    #[test]
    fn high_dimensional_arrays_10d_and_64d() {
        let shape10 = [2, 1, 2, 1, 2, 1, 2, 1, 1, 3];
        let a10 = Array::ones(DType::F32, &shape10, Order::C).unwrap();
        assert_eq!(a10.ndim(), 10);
        assert_eq!(a10.len(), 48);
        assert_eq!(a10.m_t().unwrap().shape(), &[2, 1, 2, 1, 2, 1, 2, 1, 3, 1]);
        let copied = a10.copy(Order::F);
        assert!(copied.is_f_contiguous());

        let shape64 = [1usize; crate::MAX_NDIM];
        let a64 = Array::full(DType::I8, &shape64, Scalar::I8(7), Order::C).unwrap();
        assert_eq!(a64.ndim(), 64);
        assert_eq!(a64.item_flat(0).unwrap(), Scalar::I8(7));

        let too_many = [1usize; crate::MAX_NDIM + 1];
        assert_eq!(
            Array::zeros(DType::U8, &too_many, Order::C).unwrap_err(),
            Error::TooManyDims(65)
        );
    }

    #[test]
    fn view_as_other_dtypes() {
        let a = Array::zeros(DType::F64, &[2, 3], Order::C).unwrap();
        let v = a.view_as(DType::I32).unwrap();
        assert_eq!((v.shape(), v.strides()), (&[2, 6][..], &[24, 4][..]));
        assert_eq!(v.view_as(DType::C64).unwrap().shape(), &[2, 3]);
        assert!(v.view_as(DType::C128).is_err()); // 24 bytes are not whole complex128s
        assert!(a.t().view_as(DType::I32).is_err());
        assert!(a.view_as(DType::opaque(16, 8).unwrap()).is_err());
        assert!(
            Array::zeros(DType::F64, &[], Order::C)
                .unwrap()
                .view_as(DType::I32)
                .is_err()
        );
    }

    #[test]
    fn opaque_bytes() {
        let d = DType::opaque(24, 8).unwrap();
        assert!(DType::opaque(3, 2).is_err() && DType::opaque(8, 3).is_err());
        let a = Array::zeros(d, &[4], Order::C).unwrap();
        assert_eq!(a.strides(), &[24]);
        assert_eq!(a.copy(Order::C).len(), 4);
    }

    #[test]
    fn overlap_layout_and_k_order_alloc() {
        let a = arange(12).reshape(&[3, 4]).unwrap();
        let top = a.slice(0, 0, 1, 2).unwrap();
        let bottom = a.slice(0, 2, 1, 1).unwrap();
        assert!(a.may_overlap(&top));
        assert!(!top.may_overlap(&bottom));
        assert!(a.same_layout(&a.clone()));
        assert!(!a.same_layout(&top));
        assert!(!a.has_internal_overlap());

        let row = a.slice(0, 0, 1, 1).unwrap().broadcast_to(&[3, 4]).unwrap();
        assert!(row.has_internal_overlap());

        let f_arr = Array::zeros(DType::F64, &[3, 4], Order::F).unwrap();
        let kf = Array::alloc_k_order(DType::F32, &[3, 4], &[&f_arr]).unwrap();
        assert!(kf.is_f_contiguous());

        let t_arr = a.t(); // strides [8, 32]
        let kt = Array::alloc_k_order(DType::I32, &[4, 3], &[&t_arr]).unwrap();
        assert!(kt.is_f_contiguous());

        let kc = Array::alloc_k_order(DType::I32, &[2, 3], &[]).unwrap();
        assert!(kc.is_c_contiguous());
    }

    #[test]
    fn strided_traversal_and_scalar_callbacks() {
        let a = arange(6).reshape(&[2, 3]).unwrap().t();
        let mut seen = Vec::new();
        a.for_each_strided::<i64>(|v| seen.push(v)).unwrap();
        assert_eq!(seen.len(), 6);
        assert!(a.for_each_strided::<f64>(|_| {}).is_err());

        a.update_each::<i64>(|v| *v *= 2).unwrap();
        assert_eq!(a.to_vec::<i64>().unwrap(), [0, 6, 2, 8, 4, 10]);

        let mut coords = Vec::new();
        a.for_each_scalar(|idx, s| coords.push((idx.to_vec(), s)))
            .unwrap();
        assert_eq!(
            coords,
            vec![
                (vec![0, 0], Scalar::I64(0)),
                (vec![0, 1], Scalar::I64(6)),
                (vec![1, 0], Scalar::I64(2)),
                (vec![1, 1], Scalar::I64(8)),
                (vec![2, 0], Scalar::I64(4)),
                (vec![2, 1], Scalar::I64(10)),
            ]
        );

        let mut ro = a.clone();
        ro.set_read_only();
        assert_eq!(ro.update_each::<i64>(|_| {}).unwrap_err(), Error::ReadOnly);
    }

    #[test]
    fn map_unary_binary_ternary_and_overlap_safety() {
        let a = arange(5);
        let b = a.map_unary::<i64, i64>(|x| x * 10).unwrap();
        assert_eq!(b.to_vec::<i64>().unwrap(), [0, 10, 20, 30, 40]);

        let inplace = arange(5);
        inplace
            .map_unary_into::<i64, i64>(ArrayMut::alias(&inplace), |x| x + 1)
            .unwrap();
        assert_eq!(inplace.to_vec::<i64>().unwrap(), [1, 2, 3, 4, 5]);

        // Aliased reversed slice into forward array: must preserve original inputs cleanly
        let aliased = arange(5);
        let rev = aliased.slice(0, 4, -1, 5).unwrap();
        rev.map_unary_into::<i64, i64>(ArrayMut::alias(&aliased), |x| x * 2)
            .unwrap();
        assert_eq!(aliased.to_vec::<i64>().unwrap(), [8, 6, 4, 2, 0]);

        // Broadcast binary + aliased self-add (`x = x + x[::-1]`)
        let row = Array::from_vec(vec![1i64, 2, 3], &[1, 3]).unwrap();
        let col = Array::from_vec(vec![10i64, 20], &[2, 1]).unwrap();
        let sum = row.map_binary::<i64, i64, i64>(&col, |x, y| x + y).unwrap();
        assert_eq!(sum.shape(), &[2, 3]);
        assert_eq!(sum.to_vec::<i64>().unwrap(), [11, 12, 13, 21, 22, 23]);

        let x = arange(4);
        let x_rev = x.slice(0, 3, -1, 4).unwrap();
        x.map_binary_into::<i64, i64, i64>(&x_rev, ArrayMut::alias(&x), |u, v| u + v)
            .unwrap();
        assert_eq!(x.to_vec::<i64>().unwrap(), [3, 3, 3, 3]);

        let mut s10_a = [1usize; 10];
        s10_a[2] = 3;
        let mut s10_b = [1usize; 10];
        s10_b[7] = 2;
        let a10 = Array::full(DType::F64, &s10_a, Scalar::F64(2.0), Order::C).unwrap();
        let b10 = Array::full(DType::F64, &s10_b, Scalar::F64(5.0), Order::C).unwrap();
        let c10 = a10.map_binary::<f64, f64, f64>(&b10, |u, v| u * v).unwrap();
        assert_eq!(c10.ndim(), 10);
        assert_eq!(c10.len(), 6);
        assert_eq!(c10.to_vec::<f64>().unwrap(), [10.0; 6]);

        // Ternary + aliased ternary_into
        let cond = Array::from_vec(vec![1i64, 0, 1, 0], &[4]).unwrap();
        let t1 = Array::from_vec(vec![100i64, 200, 300, 400], &[4]).unwrap();
        let t2 = Array::from_scalar(Scalar::I64(-1)).unwrap();
        let selected = cond
            .map_ternary::<i64, i64, i64, i64>(&t1, &t2, |c, x, y| if c != 0 { x } else { y })
            .unwrap();
        assert_eq!(selected.to_vec::<i64>().unwrap(), [100, -1, 300, -1]);
        let t1_rev = t1.slice(0, 3, -1, 4).unwrap();
        cond.map_ternary_into::<i64, i64, i64, i64>(
            &t1_rev,
            &t2,
            ArrayMut::alias(&t1),
            |c, x, y| {
                if c != 0 { x } else { y }
            },
        )
        .unwrap();
        assert_eq!(t1.to_vec::<i64>().unwrap(), [400, -1, 200, -1]);
    }

    #[test]
    fn row_iterators_and_error_guards() {
        let a = arange(12).reshape(&[2, 3, 2]).unwrap();
        let mut last_rows = Vec::new();
        a.for_each_row::<i64>(-1, |idx, row| last_rows.push((idx.to_vec(), row.to_vec())))
            .unwrap();
        assert_eq!(last_rows.len(), 6);
        assert_eq!(last_rows[0], (vec![0, 0], vec![0, 1]));
        assert_eq!(last_rows[5], (vec![1, 2], vec![10, 11]));

        let mut mid_rows = Vec::new();
        a.for_each_row::<i64>(1, |idx, row| mid_rows.push((idx.to_vec(), row.to_vec())))
            .unwrap();
        assert_eq!(
            mid_rows,
            vec![
                (vec![0, 0], vec![0, 2, 4]),
                (vec![0, 1], vec![1, 3, 5]),
                (vec![1, 0], vec![6, 8, 10]),
                (vec![1, 1], vec![7, 9, 11]),
            ]
        );

        // Mutate non-contiguous first axis & reversed slice
        a.update_rows::<i64>(0, |_idx, row| row.reverse()).unwrap();
        assert_eq!(
            a.to_vec::<i64>().unwrap(),
            [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]
        );

        let rev = arange(5);
        let rev_view = rev.slice(0, 4, -1, 5).unwrap();
        rev_view
            .update_rows::<i64>(0, |idx, row| {
                assert!(idx.is_empty());
                for (i, v) in row.iter_mut().enumerate() {
                    *v += i as i64;
                }
            })
            .unwrap();
        assert_eq!(rev.to_vec::<i64>().unwrap(), [4, 4, 4, 4, 4]);

        let mut ro = arange(4);
        ro.set_read_only();
        assert_eq!(
            ro.update_rows::<i64>(0, |_, _| {}).unwrap_err(),
            Error::ReadOnly
        );

        let bcast_inner = Array::from_scalar(Scalar::I64(5))
            .unwrap()
            .broadcast_to(&[2, 3])
            .unwrap();
        assert_eq!(
            bcast_inner.update_rows::<i64>(1, |_, _| {}).unwrap_err(),
            Error::InvalidValue
        );
        let bcast_outer = arange(3).broadcast_to(&[2, 3]).unwrap();
        assert_eq!(
            bcast_outer.update_rows::<i64>(1, |_, _| {}).unwrap_err(),
            Error::InvalidValue
        );
    }
    #[test]
    fn zip_lanes_into_strides_lengths_and_guards() {
        // Transposed input, lanes along axis 0 of a [3, 2] view; output lanes of length 2.
        let a = arange(6).reshape(&[2, 3]).unwrap().t();
        let out = Array::zeros(DType::I64, &[2, 2], Order::C).unwrap();
        a.zip_lanes_into::<i64, i64, _>(
            ArrayMut::alias(&out),
            0,
            1,
            || (),
            |_, src, dst| {
                dst[0] = src.iter().sum();
                dst[1] = src[0];
            },
        )
        .unwrap();
        // Columns of a are [0, 1, 2] and [3, 4, 5]; output lanes run down axis 0 of out.
        assert_eq!(out.to_vec::<i64>().unwrap(), [3, 12, 0, 3]);

        // Negative-stride input and a strided (F-order) output lane that grows.
        let rev = arange(4).slice(0, 3, -1, 4).unwrap();
        let rev_t = rev.view(0, &[4, 1], &[rev.strides()[0], 0]).unwrap();
        let wide = Array::zeros(DType::I64, &[1, 6], Order::F).unwrap();
        let wide_t = wide.t();
        rev_t
            .zip_lanes_into::<i64, i64, _>(
                ArrayMut::alias(&wide_t),
                0,
                1,
                Vec::new,
                |seen, src, dst| {
                    seen.push(src.len());
                    dst[..4].copy_from_slice(src);
                    dst[4] = 7;
                    dst[5] = seen.len() as i64;
                },
            )
            .unwrap();
        assert_eq!(wide.to_vec::<i64>().unwrap(), [3, 2, 1, 0, 7, 1]);

        // An input that overlaps the output is read before any lane is written.
        let x = arange(4).reshape(&[1, 4]).unwrap();
        let x_rev = x.slice(1, 3, -1, 4).unwrap();
        x_rev
            .zip_lanes_into::<i64, i64, _>(
                ArrayMut::alias(&x),
                1,
                1,
                || (),
                |_, src, dst| {
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d = s * 10;
                    }
                },
            )
            .unwrap();
        assert_eq!(x.to_vec::<i64>().unwrap(), [30, 20, 10, 0]);

        // Guards: read-only and internally overlapping outputs, dtype and shape mismatches.
        let mut ro = Array::zeros(DType::I64, &[1, 4], Order::C).unwrap();
        ro.set_read_only();
        let noop = |_: &mut (), _: &[i64], _: &mut [i64]| {};
        assert_eq!(
            x.zip_lanes_into(ArrayMut::alias(&ro), 1, 1, || (), noop)
                .unwrap_err(),
            Error::ReadOnly
        );
        let bcast = Array::zeros(DType::I64, &[4], Order::C)
            .unwrap()
            .broadcast_to(&[2, 4])
            .unwrap();
        let two = arange(8).reshape(&[2, 4]).unwrap();
        assert_eq!(
            two.zip_lanes_into(ArrayMut::alias(&bcast), 1, 1, || (), noop)
                .unwrap_err(),
            Error::InvalidValue
        );
        let wrong = Array::zeros(DType::I64, &[3, 4], Order::C).unwrap();
        assert_eq!(
            two.zip_lanes_into(ArrayMut::alias(&wrong), 1, 1, || (), noop)
                .unwrap_err(),
            Error::ShapeMismatch
        );
        assert!(
            two.zip_lanes_into::<f64, i64, _>(ArrayMut::alias(&wrong), 1, 1, || (), |_, _, _| {})
                .is_err()
        );
    }
}
