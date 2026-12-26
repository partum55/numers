//! Tile copies of advanced indexing: `a[idx]`, `take`, `a[idx] = v` and the like move one tile
//! (the axes that the index leaves alone) per index position. These loops copy the tiles
//! straight between the buffers, where building a view per position cost far more than the copy.

use crate::kernels::par;
use crate::{Array, Error, MAX_NDIM, Order, Result};

/// Elements copied from which gathering on threads pays off: below, the copy is bound by memory
/// and starting threads costs more than it saves.
const GRAIN: usize = 1 << 18;

/// Indices resolved and checked at a time: few enough for the first-level cache.
const BATCH: usize = 512;

/// `src.take(at, axis)` of this shape in one pass over the indices, negative ones counted from the
/// end; `None` if one of them is out of range. For numbers in C order or 1-d.
pub(crate) fn pick(src: &Array, axis: usize, at: &[i64], shape: &[usize]) -> Result<Option<Array>> {
    let src = &src.with_width()?;
    // SAFETY: `pick_into` writes every element, or fails and the array is dropped unread.
    let out = unsafe { Array::uninit(src.dtype(), shape, Order::C)? };
    Ok(pick_into(src, axis, at, &out).then_some(out))
}

/// [`pick`] into an array, which holds nothing useful where it returns false.
fn pick_into(src: &Array, axis: usize, at: &[i64], out: &Array) -> bool {
    let (shape, es) = (src.shape(), src.itemsize());
    let len = shape[axis];
    let outer: usize = shape[..axis].iter().product();
    let tile = shape[axis + 1..].iter().product::<usize>() * es;
    assert!(src.is_c_contiguous() || src.ndim() == 1);
    assert!(out.is_c_contiguous() && out.is_writeable() && out.itemsize() == es);
    assert!(out.len() * es == outer * at.len() * tile && !out.may_overlap(src));
    if tile == 0 || at.is_empty() || outer == 0 {
        return true;
    }
    let step = match src.ndim() {
        1 => src.strides()[0],
        _ => tile as isize,
    };
    // False for an index out of range among `at[from..to]`.
    let run = |o: usize, from: usize, to: usize| -> bool {
        // SAFETY: `o` is a place of the axes before `axis`, and `from..to` are places in `at`.
        let (s, d) = unsafe {
            (
                src.as_ptr().cast_const().add(o * len * tile),
                out.as_ptr().add((o * at.len() + from) * tile),
            )
        };
        let at = &at[from..to];
        // SAFETY: `s` is where the axis starts, with `len` tiles that lie `step` apart; `d` has
        // room for a tile for each index. The two arrays do not overlap.
        super::walk::simd(
            #[inline(always)]
            || unsafe {
                match tile {
                    1 => tiles::<1>(s, step, len, at, d, tile),
                    2 => tiles::<2>(s, step, len, at, d, tile),
                    4 => tiles::<4>(s, step, len, at, d, tile),
                    8 => tiles::<8>(s, step, len, at, d, tile),
                    16 => tiles::<16>(s, step, len, at, d, tile),
                    _ => tiles::<0>(s, step, len, at, d, tile),
                }
            },
        )
    };
    let grain = GRAIN.div_ceil(tile.div_ceil(es));
    if outer == 1 {
        // Elements from all over the array fill the cache that the threads of a core share.
        let _cores = (tile == es).then(par::OnCores::only);
        return par::map_pieces(at.len(), grain, |from, to| run(0, from, to))
            .into_iter()
            .all(|ok| ok);
    }
    par::map_pieces(outer, grain.div_ceil(at.len()), |from, to| {
        (from..to).all(|o| run(o, 0, at.len()))
    })
    .into_iter()
    .all(|ok| ok)
}

/// Copies the tile of `size` bytes at each index of `at`, `step` bytes apart from `src` on, to
/// `dst`, one after the other; false if an index is out of range. `N` is as in [`copy_elem`].
///
/// # Safety
/// `len` tiles are valid at `src`, `at.len()` at `dst` for writes, and they do not overlap.
#[inline(always)]
unsafe fn tiles<const N: usize>(
    src: *const u8,
    step: isize,
    len: usize,
    at: &[i64],
    mut dst: *mut u8,
    size: usize,
) -> bool {
    let mut places = [0usize; BATCH];
    for at in at.chunks(BATCH) {
        let mut out_of_range = false;
        for (p, &i) in places.iter_mut().zip(at) {
            *p = (if i < 0 { i.wrapping_add(len as i64) } else { i }) as u64 as usize;
            out_of_range |= *p >= len;
        }
        if out_of_range {
            return false;
        }
        for &p in &places[..at.len()] {
            // SAFETY: `p` is below `len`, and `dst` moves on by one tile for each index.
            unsafe {
                copy_elem::<N>(src.offset(p as isize * step), dst, size);
                dst = dst.add(size);
            }
        }
    }
    true
}

/// Coordinates along one axis, each below `below`.
pub(crate) struct Coords {
    pos: Vec<usize>,
    below: usize,
}

impl Coords {
    /// `pos`, checked to be below `below`; else the place of the first that is not.
    pub(crate) fn new(pos: Vec<usize>, below: usize) -> std::result::Result<Coords, usize> {
        match pos.iter().position(|&p| p >= below) {
            Some(bad) => Err(bad),
            None => Ok(Coords { pos, below }),
        }
    }

    /// Integer indices along an axis of length `len`, the negative ones counted from its end;
    /// else the place of the first that is out of range.
    pub(crate) fn from_ints<T: Copy + Into<i64>>(
        v: &[T],
        len: usize,
    ) -> std::result::Result<Coords, usize> {
        let pos = v
            .iter()
            .map(|&i| {
                let i: i64 = i.into();
                (if i < 0 { i.wrapping_add(len as i64) } else { i }) as u64 as usize
            })
            .collect();
        Coords::new(pos, len)
    }
}

/// Where the tile of index position `m` starts, in bytes from the start of an array.
#[derive(Clone, Copy)]
enum At<'a> {
    /// Picked by one array of coordinates along an axis of this byte stride.
    One(&'a [usize], isize),
    /// Picked by several, one per axis.
    Many(&'a [Coords], &'a [isize]),
    /// Position `m` of a block of axes in C order that steps by this many bytes.
    Step(isize),
    /// Position `m` of a block of axes in C order with these lengths and byte strides.
    Block(&'a [usize], &'a [isize]),
}

impl At<'_> {
    /// The block `shape` with byte `strides`, as one step where its axes follow each other.
    fn block<'a>(shape: &'a [usize], strides: &'a [isize]) -> At<'a> {
        let merged = (1..shape.len()).all(|i| strides[i - 1] == strides[i] * shape[i] as isize);
        match shape.len() {
            0 => At::Step(0),
            _ if merged => At::Step(strides[shape.len() - 1]),
            _ => At::Block(shape, strides),
        }
    }
}

/// One kind of [`At`], so that the loops are compiled for each and match nothing per element.
trait Pos: Copy {
    fn at(self, m: usize) -> isize;
}

#[derive(Clone, Copy)]
struct One<'a>(&'a [usize], isize);
impl Pos for One<'_> {
    #[inline(always)]
    fn at(self, m: usize) -> isize {
        self.0[m] as isize * self.1
    }
}

#[derive(Clone, Copy)]
struct Many<'a>(&'a [Coords], &'a [isize]);
impl Pos for Many<'_> {
    #[inline(always)]
    fn at(self, m: usize) -> isize {
        self.0
            .iter()
            .zip(self.1)
            .map(|(c, &s)| c.pos[m] as isize * s)
            .sum()
    }
}

#[derive(Clone, Copy)]
struct Step(isize);
impl Pos for Step {
    #[inline(always)]
    fn at(self, m: usize) -> isize {
        m as isize * self.0
    }
}

#[derive(Clone, Copy)]
struct Block<'a>(&'a [usize], &'a [isize]);
impl Pos for Block<'_> {
    #[inline(always)]
    fn at(self, m: usize) -> isize {
        let (mut m, mut off) = (m, 0);
        for (&n, &s) in self.0.iter().zip(self.1).rev() {
            off += (m % n) as isize * s;
            m /= n;
        }
        off
    }
}

/// The axes of a tile: its lengths and its byte strides in the source and the destination.
struct Axes {
    shape: [usize; MAX_NDIM],
    src: [isize; MAX_NDIM],
    dst: [isize; MAX_NDIM],
    ndim: usize,
}

impl Axes {
    /// The axes, with neighbours that step alike in both arrays merged into one.
    fn new(shape: &[usize], src: &[isize], dst: &[isize]) -> Axes {
        let mut a = Axes {
            shape: [1; MAX_NDIM],
            src: [0; MAX_NDIM],
            dst: [0; MAX_NDIM],
            ndim: 0,
        };
        for i in 0..shape.len() {
            let n = a.ndim;
            if n > 0
                && a.src[n - 1] == src[i] * shape[i] as isize
                && a.dst[n - 1] == dst[i] * shape[i] as isize
            {
                a.shape[n - 1] *= shape[i];
                a.src[n - 1] = src[i];
                a.dst[n - 1] = dst[i];
            } else {
                a.shape[n] = shape[i];
                a.src[n] = src[i];
                a.dst[n] = dst[i];
                a.ndim += 1;
            }
        }
        a
    }

    fn len(&self) -> usize {
        self.shape[..self.ndim].iter().product()
    }

    /// `f(src, dst)` with the byte offsets of each element, the last axis fastest.
    #[inline(always)]
    fn each(&self, mut f: impl FnMut(isize, isize)) {
        let n = self.ndim;
        if n == 0 {
            return f(0, 0);
        }
        let mut idx = [0usize; MAX_NDIM];
        let (mut s, mut d) = (0isize, 0isize);
        loop {
            f(s, d);
            let mut ax = n;
            loop {
                if ax == 0 {
                    return;
                }
                ax -= 1;
                idx[ax] += 1;
                s += self.src[ax];
                d += self.dst[ax];
                if idx[ax] < self.shape[ax] {
                    break;
                }
                s -= self.src[ax] * idx[ax] as isize;
                d -= self.dst[ax] * idx[ax] as isize;
                idx[ax] = 0;
            }
        }
    }
}

/// Copies one element of `es` bytes; `N` is `es` where it is a small power of two, else 0.
///
/// # Safety
/// Both pointers must be valid for `es` bytes and must not overlap.
#[inline(always)]
pub(super) unsafe fn copy_elem<const N: usize>(src: *const u8, dst: *mut u8, es: usize) {
    unsafe {
        if N == 0 {
            dst.copy_from_nonoverlapping(src, es);
        } else {
            dst.cast::<[u8; N]>()
                .write_unaligned(src.cast::<[u8; N]>().read_unaligned());
        }
    }
}

/// The copies themselves: tile `m` of `from..to` goes from `src + sa(m)` to `dst + da(m)`, for each
/// element of the `outer` axes (looped outside `m`) and of the `inner` ones (inside).
///
/// # Safety
/// Every byte offset made of `sa(m)` or `da(m)` with offsets of `outer` and `inner` must address an
/// element of `es` bytes inside the buffers of `src` and `dst`, and the source and destination
/// elements must not overlap. When this runs on several threads, no two calls write one element.
#[allow(clippy::too_many_arguments)]
unsafe fn run<const N: usize, S: Pos, D: Pos>(
    (from, to): (usize, usize),
    src: *const u8,
    sa: S,
    dst: *mut u8,
    da: D,
    outer: &Axes,
    inner: &Axes,
    es: usize,
) {
    let contiguous = inner.ndim == 0
        || (inner.src[inner.ndim - 1] == es as isize
            && inner.dst[inner.ndim - 1] == es as isize
            && inner.ndim == 1);
    let block = inner.len() * es;
    outer.each(|os, od| unsafe {
        let (src, dst) = (src.offset(os), dst.offset(od));
        if inner.ndim == 0 {
            for m in from..to {
                copy_elem::<N>(src.offset(sa.at(m)), dst.offset(da.at(m)), es);
            }
        } else if contiguous {
            for m in from..to {
                dst.offset(da.at(m))
                    .copy_from_nonoverlapping(src.offset(sa.at(m)), block);
            }
        } else {
            for m in from..to {
                let (s, d) = (src.offset(sa.at(m)), dst.offset(da.at(m)));
                inner.each(|is, id| copy_elem::<N>(s.offset(is), d.offset(id), es));
            }
        }
    });
}

/// [`run`] for the element size, over `0..count` tile positions, on threads if `threads`.
///
/// # Safety
/// As for [`run`], for all of `0..count`.
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch(
    count: usize,
    threads: bool,
    src: *const u8,
    sa: At<'_>,
    dst: *mut u8,
    da: At<'_>,
    outer: &Axes,
    inner: &Axes,
    es: usize,
) {
    // SAFETY: passed on from the caller.
    unsafe {
        match sa {
            At::One(c, s) => by_dst(count, threads, src, One(c, s), dst, da, outer, inner, es),
            At::Many(c, s) => by_dst(count, threads, src, Many(c, s), dst, da, outer, inner, es),
            At::Step(s) => by_dst(count, threads, src, Step(s), dst, da, outer, inner, es),
            At::Block(n, s) => by_dst(count, threads, src, Block(n, s), dst, da, outer, inner, es),
        }
    }
}

/// [`dispatch`] once the kind of `sa` is known.
///
/// # Safety
/// As for [`run`].
#[allow(clippy::too_many_arguments)]
unsafe fn by_dst<S: Pos>(
    count: usize,
    threads: bool,
    src: *const u8,
    sa: S,
    dst: *mut u8,
    da: At<'_>,
    outer: &Axes,
    inner: &Axes,
    es: usize,
) {
    // SAFETY: passed on from the caller.
    unsafe {
        match da {
            At::One(c, s) => go(count, threads, src, sa, dst, One(c, s), outer, inner, es),
            At::Many(c, s) => go(count, threads, src, sa, dst, Many(c, s), outer, inner, es),
            At::Step(s) => go(count, threads, src, sa, dst, Step(s), outer, inner, es),
            At::Block(n, s) => go(count, threads, src, sa, dst, Block(n, s), outer, inner, es),
        }
    }
}

/// [`run`] for the element size, once the kinds of `sa` and `da` are known.
///
/// # Safety
/// As for [`run`].
#[allow(clippy::too_many_arguments)]
unsafe fn go<S: Pos, D: Pos>(
    count: usize,
    threads: bool,
    src: *const u8,
    sa: S,
    dst: *mut u8,
    da: D,
    outer: &Axes,
    inner: &Axes,
    es: usize,
) {
    let tile = (outer.len() * inner.len()).max(1);
    let part = |from: usize, to: usize| unsafe {
        let r = (from, to);
        match es {
            1 => run::<1, S, D>(r, src, sa, dst, da, outer, inner, es),
            2 => run::<2, S, D>(r, src, sa, dst, da, outer, inner, es),
            4 => run::<4, S, D>(r, src, sa, dst, da, outer, inner, es),
            8 => run::<8, S, D>(r, src, sa, dst, da, outer, inner, es),
            16 => run::<16, S, D>(r, src, sa, dst, da, outer, inner, es),
            _ => run::<0, S, D>(r, src, sa, dst, da, outer, inner, es),
        }
    };
    if threads && count * tile >= 2 * GRAIN {
        // SAFETY: the pieces are disjoint ranges of tile positions, whose destinations the
        // caller guarantees to be disjoint too.
        unsafe { par::pieces(count, GRAIN.div_ceil(tile), part) };
    } else {
        part(0, count);
    }
}

/// Checks that each of `coords` (one per axis) is below that axis' length in `shape` and has
/// `count` entries.
fn check_coords(coords: &[Coords], shape: &[usize], count: usize) -> Result<()> {
    let fits = |(c, &n): (&Coords, &usize)| c.pos.len() == count && c.below <= n;
    if coords.len() != shape.len() || !coords.iter().zip(shape).all(fits) {
        return Err(Error::ShapeMismatch);
    }
    Ok(())
}

/// Where the fancy axes of an array with these byte `strides` pick tiles.
fn fancy_at<'a>(coords: &'a [Coords], strides: &'a [isize]) -> At<'a> {
    match coords {
        [c] => At::One(&c.pos, strides[0]),
        _ => At::Many(coords, strides),
    }
}

/// The tail axes split around the broadcast block of the destination of a gather (`insert` of
/// them before it), as source and destination byte strides.
fn split(
    tail: &[usize],
    src: &[isize],
    dst_before: &[isize],
    dst_after: &[isize],
    insert: usize,
) -> (Axes, Axes) {
    (
        Axes::new(&tail[..insert], &src[..insert], dst_before),
        Axes::new(&tail[insert..], &src[insert..], dst_after),
    )
}

/// [`gather`] to a new array of `shape`, which has elements.
pub(crate) fn gathered(
    src: &Array,
    coords: &[Coords],
    shape: &[usize],
    block: &[usize],
    insert: usize,
) -> Result<Array> {
    let src = &src.with_width()?;
    // SAFETY: `gather` writes every element, or fails and the array is dropped unread.
    let out = unsafe { Array::uninit(src.dtype(), shape, Order::C)? };
    gather(src, coords, &out, block, insert)?;
    Ok(out)
}

/// Advanced-index gather. `src` has `coords.len()` leading axes that `coords` pick from (one
/// array of `count` coordinates per axis) and then the tail axes. `dst` has the tail axes with the
/// `count` positions as a block of axes in C order inserted after the first `insert` of them:
/// `dst[t0.., m.., t1..] = src[coords[..][m], t0.., t1..]`.
fn gather(
    src: &Array,
    coords: &[Coords],
    dst: &Array,
    block: &[usize],
    insert: usize,
) -> Result<()> {
    let (k, b) = (coords.len(), block.len());
    let count: usize = block.iter().product();
    let tail = &src.shape()[k..];
    let dst_tail: Vec<usize> = [&dst.shape()[..insert], &dst.shape()[insert + b..]].concat();
    if src.dtype() != dst.dtype()
        || dst.ndim() != tail.len() + b
        || insert > tail.len()
        || dst_tail != tail
        || &dst.shape()[insert..insert + b] != block
    {
        return Err(Error::ShapeMismatch);
    }
    check_coords(coords, &src.shape()[..k], count)?;
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if dst.has_internal_overlap() || dst.may_overlap(src) {
        return Err(Error::InvalidValue);
    }
    if dst.is_empty() {
        return Ok(());
    }
    crate::vstring::adopt(dst, src);
    let (ss, ds) = (src.strides(), dst.strides());
    let (outer, inner) = split(tail, &ss[k..], &ds[..insert], &ds[insert + b..], insert);
    let sa = fancy_at(coords, &ss[..k]);
    let da = At::block(block, &ds[insert..insert + b]);
    // SAFETY: the coordinates are below the lengths of their axes and the tile offsets come from
    // the arrays' own strides over their own shapes, so every element is inside its array, whose
    // layout is valid. The destination is writeable and shares no memory with the source; threads are
    // used only when its elements are distinct, and different positions `m` write different ones.
    unsafe {
        dispatch(
            count,
            // A view whose elements share memory is written by one thread, in order.
            crate::layout::elements_distinct(
                dst.itemsize(),
                dst.shape().iter().copied().zip(ds.iter().copied()),
            ),
            src.as_ptr(),
            sa,
            dst.as_ptr(),
            da,
            &outer,
            &inner,
            src.itemsize(),
        );
    }
    Ok(())
}

/// Advanced-index scatter, the reverse of [`gather`]: `dst[coords[..][m], t0.., t1..] =
/// src[t0.., m.., t1..]`, positions in order, so that the last of repeated coordinates wins.
/// `src` may broadcast (zero strides).
pub(crate) fn scatter(
    src: &Array,
    block: &[usize],
    insert: usize,
    dst: &Array,
    coords: &[Coords],
) -> Result<()> {
    let (k, b) = (coords.len(), block.len());
    let count: usize = block.iter().product();
    let tail = &dst.shape()[k..];
    let src_tail: Vec<usize> = [&src.shape()[..insert], &src.shape()[insert + b..]].concat();
    if src.dtype() != dst.dtype()
        || src.ndim() != tail.len() + b
        || insert > tail.len()
        || src_tail != tail
        || &src.shape()[insert..insert + b] != block
    {
        return Err(Error::ShapeMismatch);
    }
    check_coords(coords, &dst.shape()[..k], count)?;
    if !dst.is_writeable() {
        return Err(Error::ReadOnly);
    }
    if dst.has_internal_overlap() || dst.may_overlap(src) {
        return Err(Error::InvalidValue);
    }
    if dst.is_empty() || src.is_empty() {
        return Ok(());
    }
    // `a[index] = b` moves the strings into the table of `a`, as `copy_into` does.
    let rehomed;
    let src = if dst.dtype().is_vstring() {
        rehomed = crate::vstring::rehome(src, dst)?;
        &rehomed
    } else {
        src
    };
    let (ss, ds) = (src.strides(), dst.strides());
    let outer = Axes::new(&tail[..insert], &ss[..insert], &ds[k..k + insert]);
    let inner = Axes::new(&tail[insert..], &ss[insert + b..], &ds[k + insert..]);
    let sa = At::block(block, &ss[insert..insert + b]);
    let da = fancy_at(coords, &ds[..k]);
    // SAFETY: as in `gather`, every offset is that of an element inside its array. The source
    // shares no memory with the destination, whose elements are distinct; repeated coordinates
    // write one element several times, in order, on this thread alone.
    unsafe {
        dispatch(
            count,
            false,
            src.as_ptr(),
            sa,
            dst.as_ptr(),
            da,
            &outer,
            &inner,
            src.itemsize(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DType;

    fn c(pos: Vec<usize>, below: usize) -> Coords {
        Coords::new(pos, below).unwrap()
    }

    fn arange(n: usize, shape: &[usize]) -> Array {
        Array::from_vec((0..n as i64).collect::<Vec<_>>(), shape).unwrap()
    }

    #[test]
    fn gathers_rows_columns_and_elements() {
        // a[[2, 0, 2]] of a 1-d array.
        let a = arange(4, &[4]);
        let out = Array::zeros(DType::I64, &[3], Order::C).unwrap();
        gather(&a, &[c(vec![2, 0, 2], 4)], &out, &[3], 0).unwrap();
        assert_eq!(out.to_vec::<i64>().unwrap(), [2, 0, 2]);
        // a[[1, 0]] of a 2x3: whole rows.
        let a = arange(6, &[2, 3]);
        let out = Array::zeros(DType::I64, &[2, 3], Order::C).unwrap();
        gather(&a, &[c(vec![1, 0], 2)], &out, &[2], 0).unwrap();
        assert_eq!(out.to_vec::<i64>().unwrap(), [3, 4, 5, 0, 1, 2]);
        // a[:, [2, 0]] of a 2x3: the fancy axis first in the source, after the rows in the result.
        let src = a.permute(&[1, 0]).unwrap();
        let out = Array::zeros(DType::I64, &[2, 2], Order::C).unwrap();
        gather(&src, &[c(vec![2, 0], 3)], &out, &[2], 1).unwrap();
        assert_eq!(out.to_vec::<i64>().unwrap(), [2, 0, 5, 3]);
        // a[[[1], [0]], [0, 2]]: two coordinate arrays broadcast to a 2x2 block.
        let out = Array::zeros(DType::I64, &[2, 2], Order::C).unwrap();
        gather(
            &a,
            &[c(vec![1, 1, 0, 0], 2), c(vec![0, 2, 0, 2], 3)],
            &out,
            &[2, 2],
            0,
        )
        .unwrap();
        assert_eq!(out.to_vec::<i64>().unwrap(), [3, 5, 0, 2]);
        // Bytes of an odd size, and a strided tail.
        let a = Array::from_vec((0..12u8).collect::<Vec<_>>(), &[4, 3]).unwrap();
        let src = a.view_as(DType::U8).unwrap().slice(1, 0, 2, 2).unwrap();
        let out = Array::zeros(DType::U8, &[2, 2], Order::C).unwrap();
        gather(&src, &[c(vec![3, 1], 4)], &out, &[2], 0).unwrap();
        assert_eq!(out.to_vec::<u8>().unwrap(), [9, 11, 3, 5]);
    }

    #[test]
    fn refuses_what_would_leave_the_arrays() {
        let a = arange(4, &[4]);
        let out = Array::zeros(DType::I64, &[1], Order::C).unwrap();
        assert!(gather(&a, &[c(vec![4], 99)], &out, &[1], 0).is_err());
        assert!(gather(&a, &[c(vec![0, 1], 4)], &out, &[1], 0).is_err());
        assert!(gather(&a, &[c(vec![0], 4)], &a.slice(0, 0, 1, 1).unwrap(), &[1], 0).is_err());
        assert!(scatter(&out, &[1], 0, &a, &[c(vec![9], 99)]).is_err());
        assert_eq!(Coords::new(vec![0, 4, 5], 4).err(), Some(1));
        assert_eq!(Coords::from_ints(&[-1i64, -5], 4).err(), Some(1));
        assert_eq!(Coords::from_ints(&[-1i32, 3], 4).unwrap().pos, [3, 3]);
    }

    #[test]
    fn scatters_in_order() {
        let a = Array::zeros(DType::I64, &[4], Order::C).unwrap();
        let v = arange(3, &[3]);
        scatter(&v, &[3], 0, &a, &[c(vec![1, 3, 1], 4)]).unwrap();
        assert_eq!(a.to_vec::<i64>().unwrap(), [0, 2, 0, 1]);
        // A broadcast scalar into columns 0 and 2 of a 2x3.
        let a = Array::zeros(DType::I64, &[2, 3], Order::C).unwrap();
        let seven = Array::from_vec(vec![7i64], &[1])
            .unwrap()
            .broadcast_to(&[2, 2])
            .unwrap();
        scatter(
            &seven,
            &[2],
            1,
            &a.permute(&[1, 0]).unwrap(),
            &[c(vec![0, 2], 3)],
        )
        .unwrap();
        assert_eq!(a.to_vec::<i64>().unwrap(), [7, 0, 7, 7, 0, 7]);
    }
}
