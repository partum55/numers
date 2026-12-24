//! `numpy.nditer` and `numpy.nested_iters`: iteration over several operands at once, in the order
//! their elements lie in memory.
//!
//! An iterator walks axes that are kept innermost first. For each it knows the length and how far
//! each operand moves along it, in bytes. NumPy's rules put the axes in memory order, turn around
//! those that every operand walks backwards, and join those without a gap between them. A buffered
//! iterator hands out pieces of buffers instead, which it fills before and stores after each piece;
//! operands that need neither a cast nor contiguous memory are handed out as they are.

use std::sync::Arc;

use crate::array::Array;
use crate::array::ArrayMut;
use crate::dtype::{Casting, DType, Operand, can_cast, result_type};
use crate::error::{Error, Result};
use crate::layout::{CopyOrder, MAX_NDIM, Order};
use crate::manip::copyto;
use crate::storage::Storage;

/// Elements in a buffer when no size is asked for.
const BUFFER: usize = 8192;

/// The flags of an iterator and of its operands, NumPy's names for them in lower case.
pub mod flag {
    pub const BUFFERED: u32 = 1;
    pub const C_INDEX: u32 = 1 << 1;
    pub const F_INDEX: u32 = 1 << 2;
    pub const MULTI_INDEX: u32 = 1 << 3;
    pub const COMMON_DTYPE: u32 = 1 << 4;
    pub const COPY_IF_OVERLAP: u32 = 1 << 5;
    pub const DELAY_BUFALLOC: u32 = 1 << 6;
    pub const EXTERNAL_LOOP: u32 = 1 << 7;
    pub const GROW_INNER: u32 = 1 << 8;
    pub const RANGED: u32 = 1 << 9;
    pub const REFS_OK: u32 = 1 << 10;
    pub const REDUCE_OK: u32 = 1 << 11;
    pub const ZEROSIZE_OK: u32 = 1 << 12;

    pub const READONLY: u32 = 1;
    pub const READWRITE: u32 = 1 << 1;
    pub const WRITEONLY: u32 = 1 << 2;
    pub const NO_BROADCAST: u32 = 1 << 3;
    pub const CONTIG: u32 = 1 << 4;
    pub const COPY: u32 = 1 << 5;
    pub const UPDATEIFCOPY: u32 = 1 << 6;
    pub const ALLOCATE: u32 = 1 << 7;
    pub const ARRAYMASK: u32 = 1 << 8;
    pub const WRITEMASKED: u32 = 1 << 9;
    pub const OVERLAP_ASSUME_ELEMENTWISE: u32 = 1 << 10;
    pub const VIRTUAL: u32 = 1 << 11;
    /// Asked for what every numers array is: aligned, of no subclass.
    pub const ALWAYS: u32 = 1 << 12;
    /// Iterated in native byte order, through a copy or buffers if need be.
    pub const NBO: u32 = 1 << 13;

    pub(super) const GLOBAL: [(&str, u32); 14] = [
        ("buffered", BUFFERED),
        ("c_index", C_INDEX),
        ("f_index", F_INDEX),
        ("multi_index", MULTI_INDEX),
        ("common_dtype", COMMON_DTYPE),
        ("copy_if_overlap", COPY_IF_OVERLAP),
        ("delay_bufalloc", DELAY_BUFALLOC),
        ("external_loop", EXTERNAL_LOOP),
        ("grow_inner", GROW_INNER),
        ("growinner", GROW_INNER),
        ("ranged", RANGED),
        ("refs_ok", REFS_OK),
        ("reduce_ok", REDUCE_OK),
        ("zerosize_ok", ZEROSIZE_OK),
    ];
    pub(super) const PER_OP: [(&str, u32); 15] = [
        ("readonly", READONLY),
        ("readwrite", READWRITE),
        ("writeonly", WRITEONLY),
        ("no_broadcast", NO_BROADCAST),
        ("contig", CONTIG),
        ("copy", COPY),
        ("updateifcopy", UPDATEIFCOPY),
        ("allocate", ALLOCATE),
        ("arraymask", ARRAYMASK),
        ("writemasked", WRITEMASKED),
        ("overlap_assume_elementwise", OVERLAP_ASSUME_ELEMENTWISE),
        ("virtual", VIRTUAL),
        ("aligned", ALWAYS),
        ("nbo", NBO),
        ("no_subtype", ALWAYS),
    ];
}
use flag::*;

fn lookup(table: &[(&str, u32)], names: &[impl AsRef<str>], what: &str) -> Result<u32> {
    names.iter().try_fold(0, |all, name| {
        let name = name.as_ref();
        match table.iter().find(|(n, _)| *n == name) {
            Some((_, f)) => Ok(all | f),
            None => Err(Error::value(format!("Unexpected {what} flag \"{name}\""))),
        }
    })
}

/// The iterator flags of these names (`"external_loop"`).
pub fn global_flags(names: &[impl AsRef<str>]) -> Result<u32> {
    lookup(&flag::GLOBAL, names, "iterator global")
}

/// The operand flags of these names (`"readwrite"`).
pub fn op_flags(names: &[impl AsRef<str>]) -> Result<u32> {
    lookup(&flag::PER_OP, names, "per-op iterator")
}

/// One operand to iterate over.
#[derive(Clone, Debug)]
pub struct OpSpec {
    /// The array, or `None` for one that the iterator allocates.
    pub array: Option<Array>,
    /// Flags from [`flag`].
    pub flags: u32,
    /// The dtype to iterate in, if not the array's.
    pub dtype: Option<DType>,
    /// The operand's axis for each axis of the iterator, negative for none.
    pub axes: Option<Vec<isize>>,
}

impl OpSpec {
    /// `array` with NumPy's default flags: read it, or allocate and write one if there is none.
    pub fn new(array: Option<Array>) -> Self {
        let flags = match array {
            Some(_) => READONLY,
            None => WRITEONLY | ALLOCATE,
        };
        OpSpec {
            array,
            flags,
            dtype: None,
            axes: None,
        }
    }
}

/// How to iterate: the other arguments of `numpy.nditer`.
#[derive(Clone, Debug)]
pub struct IterOptions {
    /// Flags from [`flag`].
    pub flags: u32,
    pub order: CopyOrder,
    pub casting: Casting,
    /// The length of each axis, negative to take it from the operands.
    pub shape: Option<Vec<isize>>,
    /// Elements in a buffer, 0 for the default.
    pub buffersize: usize,
}

impl Default for IterOptions {
    fn default() -> Self {
        IterOptions {
            flags: 0,
            order: CopyOrder::K,
            casting: Casting::Safe,
            shape: None,
            buffersize: 0,
        }
    }
}

/// An axis of the iterator.
#[derive(Clone, Debug)]
struct Axis {
    len: usize,
    /// The bytes each operand moves by.
    strides: Vec<isize>,
    /// How far the tracked C or F index moves.
    index: isize,
    at: usize,
}

#[derive(Clone, Debug)]
struct Op {
    array: Array,
    dtype: DType,
    read: bool,
    write: bool,
    contig: bool,
    masked: bool,
    /// Must go through a buffer: another dtype, or not contiguous as asked.
    cast: bool,
    /// Written over and over along some axis.
    reduce: bool,
    /// The operand that `array` is a temporary copy of, written back by [`NdIter::close`].
    writeback: Option<Array>,
}

/// The state of a buffered iterator.
///
/// A piece of `transfer` elements is handed out as `outer_len` chunks of `chunk` elements. There is
/// more than one only if an operand is reduced into: its buffer holds each of its elements once, so
/// it stands still along the core (the axes before `outer_dim`) or along `outer_dim`.
#[derive(Clone, Debug)]
struct Buffers {
    size: usize,
    core: usize,
    outer_dim: usize,
    reduce: bool,
    ops: Vec<BufferedOp>,
    transfer: usize,
    chunk: usize,
    chunk_end: usize,
    outer_len: usize,
    outer_at: usize,
    /// Whether any of the piece was handed out, so that the buffers may have changed.
    used: bool,
}

#[derive(Clone, Debug)]
struct BufferedOp {
    /// `None` if the operand itself is handed out.
    buffer: Option<Array>,
    needed: bool,
    reduce: bool,
    /// One stride leads through the whole piece.
    single_stride: bool,
    stride: isize,
    outer_stride: isize,
    /// Where the current chunk starts, in the buffer or the operand.
    chunk_start: isize,
}

/// `numpy.nditer`: an iterator over operands broadcast together.
///
/// ```
/// use numers::nditer::{NdIter, IterOptions, OpSpec, flag};
/// use numers::Array;
///
/// let a = Array::from_vec(vec![1_i64, 2, 3, 4], &[2, 2])?.t();
/// let op = OpSpec { array: Some(a), flags: flag::READONLY, dtype: None, axes: None };
/// // SAFETY: no slice of the operands is taken.
/// let mut it = unsafe { NdIter::new(vec![op], &IterOptions::default()) }?;
/// let mut seen = Vec::new();
/// loop {
///     seen.push(it.value(0)?.get_scalar(&[])?.to_f64().unwrap());
///     if !it.advance()? {
///         break;
///     }
/// }
/// assert_eq!(seen, [1.0, 2.0, 3.0, 4.0]); // memory order
/// # Ok::<(), numers::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct NdIter {
    flags: u32,
    ndim: usize,
    /// Innermost first; one axis of length 1 if there are none.
    axes: Vec<Axis>,
    /// For each of `axes`, which axis from the last it was; `-1 - axis` if walked backwards.
    perm: Vec<isize>,
    ops: Vec<Op>,
    mask: Option<usize>,
    /// Where each operand starts, and what turning axes around added to that.
    start_at: Vec<isize>,
    base_offsets: Vec<isize>,
    /// Where each operand is; of a buffered iterator, where the piece starts.
    at: Vec<isize>,
    index_start: isize,
    size: usize,
    range: (usize, usize),
    pos: usize,
    buffers: Option<Buffers>,
    /// The buffer size asked for.
    buffersize: usize,
    delayed: bool,
    /// Whether the iteration is over, and whether [`Nested::next`] has reached an element.
    finished: bool,
    started: bool,
}

fn shape_words(dims: &[isize]) -> String {
    let skip = dims.iter().take_while(|&&n| n < 0).count();
    let words: Vec<String> = dims[skip..]
        .iter()
        .map(|&n| match n {
            0.. => n.to_string(),
            _ => "newaxis".into(),
        })
        .collect();
    let comma = if dims.len() == 1 && skip == 0 {
        ","
    } else {
        ""
    };
    format!("({}{comma})", words.join(","))
}

fn signed(shape: &[usize]) -> Vec<isize> {
    shape.iter().map(|&n| n as isize).collect()
}

/// The length of the operand's axis for each axis of the iterator, -1 where it has none.
fn remapped(a: &Array, axes: impl Iterator<Item = isize>) -> Vec<isize> {
    axes.map(|i| {
        usize::try_from(i)
            .ok()
            .and_then(|i| a.shape().get(i))
            .map_or(-1, |&n| n as isize)
    })
    .collect()
}

fn check_flags(flags: u32) -> Result<()> {
    if flags & C_INDEX != 0 && flags & F_INDEX != 0 {
        return Err(Error::value(
            "Iterator flags C_INDEX and F_INDEX cannot both be specified",
        ));
    }
    if flags & EXTERNAL_LOOP != 0 {
        if flags & (C_INDEX | F_INDEX | MULTI_INDEX) != 0 {
            return Err(Error::value(LOOP_WITH_INDEX));
        }
        if flags & RANGED != 0 && flags & BUFFERED == 0 {
            return Err(Error::value(
                "Iterator flag RANGED cannot be used with the flag EXTERNAL_LOOP unless BUFFERED \
                 is also enabled",
            ));
        }
    }
    Ok(())
}

const LOOP_WITH_INDEX: &str = "Iterator flag EXTERNAL_LOOP cannot be used if an index or \
                               multi-index is being tracked";
const TOO_LARGE: &str = "iterator is too large";

fn check_op_axes(specs: &[OpSpec]) -> Result<()> {
    for (iop, axes) in specs.iter().enumerate() {
        let mut seen = [false; MAX_NDIM];
        for &i in axes.axes.iter().flatten().filter(|i| **i >= 0) {
            let what = match seen.get_mut(i as usize) {
                None => "invalid values",
                Some(s) if *s => "duplicate value",
                Some(s) => {
                    *s = true;
                    continue;
                }
            };
            return Err(Error::value(format!(
                "The 'op_axes' provided to the iterator constructor for operand {iop} contained \
                 {what} {i}"
            )));
        }
    }
    Ok(())
}

fn check_op_flags(flags: u32) -> Result<()> {
    let msg = match (flags & (READONLY | READWRITE | WRITEONLY)).count_ones() {
        0 => {
            "None of the iterator flags READWRITE, READONLY, or WRITEONLY were specified for an \
             operand"
        }
        1 if flags & READONLY == 0 && flags & (COPY | UPDATEIFCOPY) == COPY => {
            "If an iterator operand is writeable, must use the flag UPDATEIFCOPY instead of COPY"
        }
        1 if flags & WRITEMASKED != 0 && flags & READONLY != 0 => {
            "The iterator flag WRITEMASKED may only be used with READWRITE or WRITEONLY"
        }
        1 if flags & WRITEMASKED != 0 && flags & ARRAYMASK != 0 => {
            "The iterator flag WRITEMASKED may not be used together with ARRAYMASK"
        }
        1 if flags & VIRTUAL != 0 && flags & READWRITE == 0 => {
            "The iterator flag VIRTUAL should be be used together with READWRITE"
        }
        1 => return Ok(()),
        _ => {
            "Only one of the iterator flags READWRITE, READONLY, and WRITEONLY may be specified \
             for an operand"
        }
    };
    Err(Error::value(msg))
}

/// Whether two elements of `a` may lie on each other: unless each axis steps over all shorter ones.
fn may_overlap_itself(a: &Array) -> bool {
    let mut axes: Vec<(usize, usize)> = a
        .shape()
        .iter()
        .zip(a.strides())
        .filter(|&(&n, _)| n > 1)
        .map(|(&n, &s)| (s.unsigned_abs(), n))
        .collect();
    axes.sort_unstable();
    let mut span = a.itemsize();
    axes.iter().any(|&(s, n)| {
        let hit = s < span;
        span += s * (n - 1);
        hit
    })
}

/// The dtype to iterate `a` in for the dtype `want` asked for, which may leave its size open.
fn adapted(a: &Array, want: DType) -> Result<DType> {
    let open = match want {
        DType::Str(0) | DType::Bytes(0) | DType::Opaque { size: 0, .. } => true,
        DType::Datetime(u) | DType::Timedelta(u) => u.is_generic(),
        _ => false,
    };
    Ok(match open {
        true if a.dtype().kind_char() == want.kind_char() => a.dtype(),
        true => a.astype(want)?.dtype(),
        false => want,
    })
}

/// An operand while the iterator is being made.
struct Draft {
    spec: OpSpec,
    dtype: Option<DType>,
    read: bool,
    write: bool,
    cast: bool,
    reduce: bool,
    force_copy: bool,
}

impl Draft {
    fn new(spec: OpSpec, flags: u32) -> Result<Self> {
        check_op_flags(spec.flags)?;
        let read = spec.flags & WRITEONLY == 0;
        let write = spec.flags & READONLY == 0;
        let dtype = match &spec.array {
            None => {
                if spec.flags & (ALLOCATE | VIRTUAL) == 0 {
                    return Err(Error::value(
                        "Iterator operand was NULL, but neither the ALLOCATE nor the VIRTUAL flag \
                         was specified",
                    ));
                }
                if spec.flags & ALLOCATE != 0 && !write {
                    return Err(Error::value(
                        "Automatic allocation was requested for an iterator operand, but it wasn't \
                         flagged for writing",
                    ));
                }
                if spec.flags & ALLOCATE != 0
                    && flags & (BUFFERED | DELAY_BUFALLOC) == BUFFERED
                    && read
                {
                    return Err(Error::value(
                        "Automatic allocation was requested for an iterator operand, and it was \
                         flagged as readable, but buffering  without delayed allocation was enabled",
                    ));
                }
                let mask = (spec.flags & ARRAYMASK != 0).then_some(DType::Bool);
                spec.dtype.or(mask)
            }
            Some(_) if spec.flags & VIRTUAL != 0 => {
                return Err(Error::value(
                    "Iterator operand flag VIRTUAL was specified, but the operand was not NULL",
                ));
            }
            Some(a) => {
                if write && !a.is_writeable() {
                    return Err(Error::value(
                        "operand array with iterator write flag set is read-only",
                    ));
                }
                if flags & ZEROSIZE_OK == 0 && a.is_empty() {
                    return Err(Error::value(
                        "Iteration of zero-sized operands is not enabled",
                    ));
                }
                if spec.flags & ARRAYMASK != 0 && !matches!(a.dtype(), DType::Bool | DType::U8) {
                    return Err(Error::Type(
                        "Iterator ARRAYMASK operand must be of dtype bool or uint8".into(),
                    ));
                }
                Some(match spec.dtype {
                    Some(d) => adapted(a, d)?,
                    None => a.dtype(),
                })
            }
        };
        Ok(Draft {
            spec,
            dtype,
            read,
            write,
            cast: false,
            reduce: false,
            force_copy: false,
        })
    }

    /// Which axis of the operand the iterator's `axis` of `ndim` is.
    fn axis(&self, axis: usize, ndim: usize) -> Option<usize> {
        match &self.spec.axes {
            Some(map) => usize::try_from(map[axis]).ok(),
            None => {
                let own = self.spec.array.as_ref().map_or(ndim, Array::ndim);
                (axis + own).checked_sub(ndim)
            }
        }
    }

    fn check_reduction(&mut self, flags: u32, dim: isize) -> Result<()> {
        if !self.write {
            return Ok(());
        }
        if flags & REDUCE_OK == 0 {
            return Err(Error::value(format!(
                "output operand requires a reduction along dimension {dim}, but the reduction is \
                 not enabled. The dimension size of 1 does not match the expected output shape."
            )));
        }
        if !self.read {
            return Err(Error::value(
                "output operand requires a reduction, but is flagged as write-only, not read-write",
            ));
        }
        if self.spec.flags & ARRAYMASK != 0 {
            return Err(Error::value(
                "output operand requires a reduction, but is flagged as the ARRAYMASK operand \
                 which is not permitted to be the result of a reduction",
            ));
        }
        self.reduce = true;
        Ok(())
    }

    /// Checks the casts between the operand and the dtype it is iterated in.
    fn check_casting(&mut self, iop: usize, casting: Casting) -> Result<()> {
        let (Some(a), Some(to)) = (&self.spec.array, self.dtype) else {
            return Ok(());
        };
        let from = a.dtype();
        if from == to {
            return Ok(());
        }
        let rule = casting.name();
        let (f, t) = (from.repr_text(), to.repr_text());
        if self.read && !can_cast(from, to, casting) {
            return Err(Error::dtype(format!(
                "Iterator operand {iop} dtype could not be cast from dtype({f}) to dtype({t}) \
                 according to the rule '{rule}'"
            )));
        }
        if self.write && !can_cast(to, from, casting) {
            return Err(Error::dtype(format!(
                "Iterator requested dtype could not be cast from dtype({t}) to dtype({f}), the \
                 operand {iop} dtype, according to the rule '{rule}'"
            )));
        }
        self.cast = true;
        Ok(())
    }
}

/// The shape that the operands broadcast to together.
fn broadcast(drafts: &[Draft], ndim: usize, want: Option<&[isize]>) -> Result<Vec<usize>> {
    let mut shape: Vec<usize> = match want {
        Some(s) => s.iter().map(|&n| usize::try_from(n).unwrap_or(1)).collect(),
        None => vec![1; ndim],
    };
    let mut fits = true;
    for (iop, d) in drafts.iter().enumerate() {
        let Some(a) = &d.spec.array else {
            continue;
        };
        if d.spec.axes.is_none() && a.ndim() > ndim {
            return Err(Error::value(
                "input operand has more dimensions than allowed by the axis remapping",
            ));
        }
        for (axis, n) in shape.iter_mut().enumerate() {
            let Some(i) = d.axis(axis, ndim) else {
                continue;
            };
            let Some(&len) = a.shape().get(i) else {
                return Err(Error::value(format!(
                    "Iterator input op_axes[{iop}][{}] (=={i}) is not a valid axis of op[{iop}], \
                     which has {} dimensions ",
                    ndim - axis - 1,
                    a.ndim()
                )));
            };
            if *n == 1 {
                *n = len;
            } else if len != *n && len != 1 {
                fits = false;
            }
        }
        if !fits {
            break;
        }
    }
    let kept = want.is_none_or(|w| w.iter().zip(&shape).all(|(&w, &n)| w != 1 || n == 1));
    if fits && kept {
        return Ok(shape);
    }
    let mapped = want.is_some() || drafts.iter().any(|d| d.spec.axes.is_some());
    let mut shapes = String::new();
    for d in drafts {
        let Some(a) = &d.spec.array else {
            continue;
        };
        shapes += &shape_words(&signed(a.shape()));
        if let Some(axes) = &d.spec.axes {
            shapes += "->";
            shapes += &shape_words(&remapped(a, axes.iter().copied()));
        }
        shapes += " ";
    }
    let what = if mapped {
        "remapped shapes [original->remapped]: "
    } else {
        "shapes "
    };
    let asked = want.map_or(String::new(), |w| {
        format!(" and requested shape {}", shape_words(w))
    });
    Err(Error::value(format!(
        "operands could not be broadcast together with {what}{shapes}{asked}"
    )))
}

fn not_broadcast(d: &Draft, a: &Array, ndim: usize, shape: &[usize]) -> Error {
    let output = if d.write { "output " } else { "" };
    let mapped = d.spec.axes.as_ref().map_or(String::new(), |axes| {
        let dims = remapped(a, (0..ndim).map(|i| axes[ndim - i - 1]));
        format!(" [remapped to {}]", shape_words(&dims))
    });
    Error::value(format!(
        "non-broadcastable {output}operand with shape {}{mapped} doesn't match the broadcast shape \
         {}",
        shape_words(&signed(a.shape())),
        shape_words(&signed(shape))
    ))
}

/// The iterator's axes over `shape`, innermost first.
fn make_axes(drafts: &mut [Draft], shape: &[usize], flags: u32) -> Result<Vec<Axis>> {
    let ndim = shape.len();
    let mut axes = Vec::with_capacity(ndim.max(1));
    for (dim, axis) in (0..ndim).rev().enumerate() {
        let len = shape[axis];
        let mut strides = vec![0; drafts.len()];
        for (d, stride) in drafts.iter_mut().zip(&mut strides) {
            let own = d.axis(axis, ndim);
            let by_map = d.spec.axes.is_some();
            let Some(a) = d.spec.array.clone() else {
                // An axis that an output lacks reduces along it.
                if own.is_none() && len != 1 {
                    d.check_reduction(flags, -1)?;
                }
                continue;
            };
            let fixed = d.spec.flags & NO_BROADCAST != 0;
            match own {
                Some(i) if len != 1 && a.shape()[i] != 1 => *stride = a.strides()[i],
                None if len == 1 && fixed && !by_map => {
                    return Err(not_broadcast(d, &a, ndim, shape));
                }
                _ if len == 1 => {}
                _ => {
                    if fixed && (own.is_some() || !by_map) {
                        return Err(not_broadcast(d, &a, ndim, shape));
                    }
                    let named = match own {
                        Some(i) if by_map => i as isize,
                        None if by_map => -1,
                        _ => dim as isize,
                    };
                    d.check_reduction(flags, named)?;
                }
            }
        }
        axes.push(Axis {
            len,
            strides,
            index: 0,
            at: 0,
        });
    }
    if axes.is_empty() {
        axes.push(Axis {
            len: 1,
            strides: vec![0; drafts.len()],
            index: 0,
            at: 0,
        });
    }
    let mut step = 1;
    let mut number = |axis: &mut Axis| {
        axis.index = if axis.len == 1 { 0 } else { step };
        step = step.wrapping_mul(axis.len as isize);
    };
    if flags & C_INDEX != 0 {
        axes.iter_mut().for_each(&mut number);
    } else if flags & F_INDEX != 0 {
        axes.iter_mut().rev().for_each(&mut number);
    }
    Ok(axes)
}

/// The axes from the smallest strides to the largest, in C order where the operands disagree.
fn memory_order(axes: &[Axis]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..axes.len()).collect();
    for i in 1..order.len() {
        let axis = order[i];
        let mut to = i;
        for j in (0..i).rev() {
            let mut swap = None;
            for (x, y) in axes[axis].strides.iter().zip(&axes[order[j]].strides) {
                if *x != 0 && *y != 0 {
                    if y.unsigned_abs() <= x.unsigned_abs() {
                        swap = Some(false);
                    } else {
                        swap = swap.or(Some(true));
                    }
                }
            }
            match swap {
                Some(true) => to = j,
                Some(false) => break,
                None => {}
            }
        }
        order[to..=i].rotate_right(1);
    }
    order
}

impl NdIter {
    /// An iterator over `specs`, which stands at its first element.
    ///
    /// # Safety
    /// The iterator writes into its operands and buffers as it moves and closes, and hands out
    /// arrays over that memory. As long as it is used: no reference into it may be alive (from
    /// [`Array::as_slice`] or anything else that borrows elements), and no other thread may read
    /// or write the elements it writes.
    pub unsafe fn new(specs: Vec<OpSpec>, options: &IterOptions) -> Result<Self> {
        let flags = options.flags;
        if specs.is_empty() {
            return Err(Error::value("Must provide at least one operand"));
        }
        check_flags(flags)?;
        check_op_axes(&specs)?;
        let mapped = specs.iter().find_map(|s| s.axes.as_ref()).map(Vec::len);
        let ndim = match (mapped, &options.shape) {
            (Some(n), Some(s)) if n != s.len() => {
                return Err(Error::value(
                    "'op_axes' and 'itershape' must have the same number of entries equal to the \
                     iterator ndim",
                ));
            }
            (Some(n), _) => n,
            (None, Some(s)) => s.len(),
            (None, None) => specs
                .iter()
                .filter_map(|s| s.array.as_ref())
                .map(Array::ndim)
                .max()
                .unwrap_or(0),
        };
        if ndim > MAX_NDIM {
            return Err(Error::value(format!(
                "Cannot construct an iterator with more than {MAX_NDIM} dimensions ({ndim} were \
                 requested for op_axes)"
            )));
        }
        if specs
            .iter()
            .any(|s| s.axes.as_ref().is_some_and(|a| a.len() != ndim))
        {
            return Err(Error::value(
                "Each entry of op_axes must have the same size",
            ));
        }
        let mut drafts = specs
            .into_iter()
            .map(|s| Draft::new(s, flags))
            .collect::<Result<Vec<_>>>()?;
        let is_mask = |d: &Draft| d.spec.flags & ARRAYMASK != 0;
        if drafts.iter().filter(|d| is_mask(d)).count() > 1 {
            return Err(Error::value(
                "Only one iterator operand may receive an ARRAYMASK flag",
            ));
        }
        let mask = drafts.iter().position(is_mask);
        match (mask, drafts.iter().any(|d| d.spec.flags & WRITEMASKED != 0)) {
            (None, true) => {
                return Err(Error::value(
                    "An iterator operand was flagged as WRITEMASKED, but no ARRAYMASK operand was \
                     given to supply the mask",
                ));
            }
            (Some(_), false) => {
                return Err(Error::value(
                    "An iterator operand was flagged as the ARRAYMASK, but no WRITEMASKED operands \
                     were given to use the mask",
                ));
            }
            _ => {}
        }

        let shape = broadcast(&drafts, ndim, options.shape.as_deref())?;
        let mut axes = make_axes(&mut drafts, &shape, flags)?;
        let size = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|&n| isize::try_from(n).is_ok())
            .ok_or_else(|| Error::value(TOO_LARGE))?;

        // The order of the axes, and which to walk backwards.
        let mut perm: Vec<isize> = (0..ndim as isize).collect();
        let mut base_offsets = vec![0; drafts.len()];
        let mut index_start = 0;
        let fortran = match options.order {
            CopyOrder::F => true,
            CopyOrder::A => drafts
                .iter()
                .filter_map(|d| d.spec.array.as_ref())
                .all(Array::is_f_contiguous),
            CopyOrder::C | CopyOrder::K => false,
        };
        if fortran {
            axes.reverse();
            perm.reverse();
        }
        if options.order == CopyOrder::K {
            if ndim > 1 {
                let order = memory_order(&axes);
                perm = order.iter().map(|&i| i as isize).collect();
                axes = order.iter().map(|&i| axes[i].clone()).collect();
            }
            if drafts.iter().all(|d| d.spec.array.is_some()) {
                for (axis, p) in axes.iter_mut().zip(&mut perm) {
                    if axis.strides.iter().any(|&s| s < 0) && axis.strides.iter().all(|&s| s <= 0) {
                        let last = axis.len as isize - 1;
                        for (s, base) in axis.strides.iter_mut().zip(&mut base_offsets) {
                            *base += last * *s;
                            *s = -*s;
                        }
                        index_start += last * axis.index;
                        axis.index = -axis.index;
                        *p = -1 - *p;
                    }
                }
            }
        }

        // The dtypes, and the arrays to allocate in the order of iteration.
        let common = flags & COMMON_DTYPE != 0;
        if common || drafts.iter().any(|d| d.dtype.is_none()) {
            let known: Vec<Operand> = drafts
                .iter()
                .filter(|d| common || d.read)
                .filter_map(|d| d.dtype.map(Operand::Array))
                .collect();
            if known.is_empty() {
                return Err(Error::dtype(
                    "no arrays or types available to calculate result type",
                ));
            }
            let dtype = match drafts[0].dtype {
                // Any dtype goes with itself, also one that does not promote.
                // Two or more in the other byte order give a native one, as in NumPy.
                Some(d)
                    if (d.is_native() || known.len() == 1)
                        && known.iter().all(|k| *k == Operand::Array(d)) =>
                {
                    d
                }
                _ => result_type(&known)?,
            };
            for d in &mut drafts {
                if common || d.dtype.is_none() {
                    d.dtype = Some(dtype);
                }
            }
        }
        for (iop, d) in drafts.iter_mut().enumerate() {
            if d.spec.flags & NBO != 0 {
                d.dtype = d.dtype.map(DType::native);
            }
            d.check_casting(iop, options.casting)?;
        }
        if flags & COPY_IF_OVERLAP != 0 {
            mark_overlaps(&mut drafts);
        }
        let mut it = NdIter {
            flags,
            ndim,
            axes,
            perm,
            ops: Vec::with_capacity(drafts.len()),
            mask,
            start_at: base_offsets.clone(),
            base_offsets,
            at: Vec::new(),
            index_start,
            size,
            range: (0, size),
            pos: 0,
            buffers: None,
            buffersize: options.buffersize,
            delayed: false,
            finished: size == 0,
            started: false,
        };
        for (iop, d) in drafts.into_iter().enumerate() {
            let op = it.place(iop, d)?;
            it.ops.push(op);
        }
        if let Some(m) = mask {
            // One mask value for each element written, or a later one could forbid a done write.
            let bad = |op: &(usize, &Op)| {
                op.1.masked
                    && op.1.reduce
                    && it
                        .axes
                        .iter()
                        .any(|a| a.strides[m] != 0 && a.strides[op.0] == 0)
            };
            if it.ops.iter().enumerate().any(|op| bad(&op)) {
                return Err(Error::value(
                    "Iterator reduction operand is WRITEMASKED, but also broadcasts to multiple \
                     mask values. There can be only one mask value per WRITEMASKED element.",
                ));
            }
        }
        it.at = it.start_at.clone();
        if flags & MULTI_INDEX == 0 {
            it.coalesce();
        }
        if flags & BUFFERED != 0 {
            it.set_up_buffers(options.buffersize);
            it.delayed = flags & DELAY_BUFALLOC != 0;
            if !it.delayed {
                it.allocate_buffers()?;
                it.fill()?;
            }
        }
        Ok(it)
    }

    /// The array that the iterator uses for an operand: the operand, a new one or a copy, whose
    /// strides then replace those of the operand.
    fn place(&mut self, iop: usize, d: Draft) -> Result<Op> {
        let dtype = d.dtype.expect("settled above");
        let copies = d.spec.flags & (COPY | UPDATEIFCOPY) != 0;
        let mut op = Op {
            array: Array::zeros(DType::Bool, &[], Order::C)?,
            dtype,
            read: d.read,
            write: d.write,
            contig: d.spec.flags & CONTIG != 0,
            masked: d.spec.flags & WRITEMASKED != 0,
            cast: d.cast,
            reduce: d.reduce,
            writeback: None,
        };
        let map = d.spec.axes.as_deref();
        match d.spec.array {
            None => {
                op.array = self.new_array(dtype, map, None)?;
                // A string dtype without a length gets one with the array.
                op.dtype = op.array.dtype();
                self.move_to(iop, &op.array, map);
                op.cast = false;
            }
            Some(a) if d.force_copy || d.cast && (copies || !d.write && a.ndim() == 0) => {
                op.array = self.new_array(dtype, map, Some(a.shape()))?;
                if d.read {
                    copyto(ArrayMut::alias(&op.array), &a, Casting::Unsafe, None)?;
                }
                if d.write {
                    op.writeback = Some(a);
                }
                self.move_to(iop, &op.array, map);
                op.cast = false;
            }
            Some(_) if d.cast && self.flags & BUFFERED == 0 => {
                return Err(Error::dtype(
                    "Iterator operand required copying or buffering, but neither copying nor \
                     buffering was enabled",
                ));
            }
            Some(a) => op.array = a,
        }
        if op.contig && self.axes[0].strides[iop] != dtype.size() as isize {
            op.cast = true;
            if self.flags & BUFFERED == 0 {
                return Err(Error::dtype(
                    "Iterator operand required buffering, to be contiguous as requested, but \
                     buffering is not enabled",
                ));
            }
        }
        Ok(op)
    }

    /// Which axis of the iterator, counted from the first, `axes[i]` is, and whether it runs
    /// backwards.
    fn original(&self, i: usize) -> (usize, bool) {
        let p = self.perm[i];
        let back = if p < 0 { -1 - p } else { p } as usize;
        (self.ndim - 1 - back, p < 0)
    }

    /// The axis of an operand of `own` axes that `axes[i]` walks.
    fn axis_of(&self, i: usize, map: Option<&[isize]>, own: usize) -> Option<usize> {
        let axis = self.original(i).0;
        match map {
            Some(map) => usize::try_from(map[axis]).ok(),
            None => (axis + own).checked_sub(self.ndim),
        }
    }

    /// A new array whose elements lie in the order of iteration, of `shape` or of the iterator's.
    fn new_array(
        &self,
        dtype: DType,
        map: Option<&[isize]>,
        shape: Option<&[usize]>,
    ) -> Result<Array> {
        const MAPPING: &str = "automatically allocated output array specified with an inconsistent \
                               axis mapping; the axis mapping";
        let dtype = dtype.allocated();
        let own = shape.map_or(self.ndim, <[usize]>::len);
        let mut dims = shape.map_or_else(|| vec![0; own], <[usize]>::to_vec);
        let mut strides: Vec<Option<isize>> = vec![None; own];
        let mut step = dtype.size() as isize;
        let mut used = 0;
        for i in 0..self.ndim {
            let Some(axis) = self.axis_of(i, map, own) else {
                continue;
            };
            if axis >= own {
                return Err(Error::value(format!(
                    "{MAPPING} cannot include dimension {axis} which is too large for the iterator \
                     dimension of {own}."
                )));
            }
            used += 1;
            if shape.is_none() {
                dims[axis] = self.axes[i].len;
            }
            strides[axis] = Some(step);
            step = step
                .checked_mul(dims[axis] as isize)
                .ok_or_else(|| Error::value("array is too big"))?;
        }
        if shape.is_none() {
            if let Some(gap) = strides[..used].iter().position(Option::is_none) {
                return Err(Error::value(format!(
                    "{MAPPING} is missing an entry for dimension {gap}."
                )));
            }
            dims.truncate(used);
            strides.truncate(used);
        }
        if dims.contains(&0) {
            return Array::zeros(dtype, &dims, Order::C);
        }
        // Axes that the iterator does not walk lie closest together, in C order.
        let mut factor = 1;
        let mut inner = vec![0; dims.len()];
        for axis in (0..dims.len()).rev().filter(|&i| strides[i].is_none()) {
            inner[axis] = factor * dtype.size() as isize;
            factor *= dims[axis] as isize;
        }
        let strides: Vec<isize> = strides
            .iter()
            .zip(inner)
            .map(|(s, inner)| s.map_or(inner, |s| s * factor))
            .collect();
        let bytes = crate::layout::checked_count(&dims)
            .and_then(|n| n.checked_mul(dtype.size()))
            .filter(|&n| isize::try_from(n).is_ok())
            .ok_or_else(|| Error::value("array is too big"))?;
        Array::new(
            Arc::new(Storage::try_zeroed(bytes)?),
            0,
            dtype,
            &dims,
            &strides,
            true,
        )
    }

    /// Walks `a` for the operand `iop`, from its first element.
    fn move_to(&mut self, iop: usize, a: &Array, map: Option<&[isize]>) {
        let mut base = 0;
        for i in 0..self.ndim {
            let Some(axis) = self.axis_of(i, map, a.ndim()) else {
                continue;
            };
            if a.shape()[axis] == 1 {
                continue;
            }
            let stride = a.strides()[axis];
            self.axes[i].strides[iop] = if self.original(i).1 {
                base += stride * (a.shape()[axis] as isize - 1);
                -stride
            } else {
                stride
            };
        }
        self.start_at[iop] = base;
        self.base_offsets[iop] = base;
    }

    /// Joins neighbouring axes that all operands (and the index) walk without a gap.
    fn coalesce(&mut self) {
        if self.ndim <= 1 {
            return;
        }
        let steps = |a: &Axis| {
            let mut s = a.strides.clone();
            s.push(a.index);
            s
        };
        let mut joined: Vec<Axis> = Vec::with_capacity(self.axes.len());
        for axis in self.axes.drain(..) {
            let Some(last) = joined.last_mut() else {
                joined.push(axis);
                continue;
            };
            let fits = steps(last).iter().zip(steps(&axis)).all(|(&inner, outer)| {
                last.len == 1 && inner == 0
                    || axis.len == 1 && outer == 0
                    || inner * last.len as isize == outer
            });
            if !fits {
                joined.push(axis);
                continue;
            }
            last.len *= axis.len;
            for (s, outer) in last.strides.iter_mut().zip(&axis.strides) {
                if *s == 0 {
                    *s = *outer;
                }
            }
            if last.index == 0 {
                last.index = axis.index;
            }
        }
        self.axes = joined;
        if self.axes.len() < self.ndim {
            self.ndim = self.axes.len();
            self.perm = (0..self.ndim as isize).collect();
        }
    }

    /// Decides how much to buffer at once, and which operands. NumPy weighs the number of pieces
    /// against the number of operands that a larger piece makes it copy.
    fn set_up_buffers(&mut self, wanted: usize) {
        let limit = if wanted == 0 { BUFFER } else { wanted };
        let grow = self.flags & GROW_INNER != 0;
        let nop = self.ops.len();
        let mut cost = 1 + self.ops.iter().filter(|o| o.cast).count();
        // How many axes one stride of the operand leads through, and the axis it is reduced over.
        let mut straight = vec![1; nop];
        let mut reduced = vec![0; nop];
        let mut reduce_dim = 0;
        let mut size = self.axes[0].len;
        let (mut dim, mut best_cost, mut best_size, mut core) = (0, cost, size, 1);
        for i in 1..self.ndim {
            if reduce_dim > 0 || size >= limit && (cost > 1 || !grow) {
                break;
            }
            let (inner, outer) = (&self.axes[i - 1], &self.axes[i]);
            for (k, op) in self.ops.iter().enumerate() {
                if straight[k] == i {
                    if inner.strides[k] * inner.len as isize == outer.strides[k] {
                        straight[k] += 1;
                        continue;
                    }
                    cost += usize::from(!op.cast);
                }
                if op.reduce && (outer.strides[k] == 0 || inner.strides[k] == 0) {
                    reduced[k] = i;
                    reduce_dim = i;
                }
            }
            let inside = size;
            size *= outer.len;
            if size == 0 {
                break;
            }
            let capped = if size > limit && (cost > 1 || !grow) {
                limit
            } else {
                size
            };
            if cost as f64 * best_size as f64 <= best_cost as f64 * capped as f64 {
                (dim, best_cost, best_size, core) = (i, cost, size, inside);
            }
        }
        let reduce = reduce_dim > 0 && dim == reduce_dim;
        let mut any = false;
        let mut ops = Vec::with_capacity(nop);
        for (k, op) in self.ops.iter().enumerate() {
            let mut needed = op.cast;
            let keeps_moving = op.contig && !op.write;
            let (step, outer) = (self.axes[0].strides[k], self.axes[reduce_dim].strides[k]);
            let by_reduce = reduce
                && (reduced[k] == dim
                    || straight[k] == dim && !needed
                    || outer == 0 && straight[k] <= dim && !keeps_moving);
            let single_stride = straight[k] + usize::from(by_reduce) > dim;
            needed |= !single_stride;
            any |= needed;
            let item = op.dtype.size() as isize;
            let (stride, outer_stride) = match (needed, by_reduce) {
                (false, _) => (step, outer),
                (true, true) if outer == 0 => (item, 0),
                (true, true) => (0, item),
                (true, false) if single_stride && step == 0 && !keeps_moving => (0, 0),
                (true, false) => (item, item * core as isize),
            };
            ops.push(BufferedOp {
                buffer: None,
                needed,
                reduce: by_reduce,
                single_stride,
                stride,
                outer_stride,
                chunk_start: 0,
            });
        }
        if (any || !grow) && limit < best_size {
            best_size = core * (limit / core);
        }
        self.buffers = Some(Buffers {
            size: best_size,
            core,
            outer_dim: dim,
            reduce,
            ops,
            transfer: 0,
            chunk: 0,
            chunk_end: 0,
            outer_len: 1,
            outer_at: 0,
            used: false,
        });
    }

    fn allocate_buffers(&mut self) -> Result<()> {
        let Some(b) = &mut self.buffers else {
            return Ok(());
        };
        for (to, op) in b.ops.iter_mut().zip(&self.ops).filter(|(b, _)| b.needed) {
            to.buffer = Some(Array::zeros(op.dtype, &[b.size.max(1)], Order::C)?);
        }
        Ok(())
    }

    /// Moves to the element `pos` in the order of iteration, without touching the buffers.
    fn seek(&mut self, pos: usize) {
        self.pos = pos;
        self.at.copy_from_slice(&self.start_at);
        let mut rest = pos;
        for axis in &mut self.axes {
            axis.at = rest % axis.len.max(1);
            rest /= axis.len.max(1);
            for (at, s) in self.at.iter_mut().zip(&axis.strides) {
                *at += axis.at as isize * s;
            }
        }
    }

    /// Fills the buffers from the current element on, as far as they reach.
    fn fill(&mut self) -> Result<()> {
        let (pos, end) = (self.pos, self.range.1);
        let Some(b) = &mut self.buffers else {
            return Ok(());
        };
        let outer = &self.axes[b.outer_dim];
        let into_core = pos % b.core;
        b.transfer = if into_core > 0 {
            b.core - into_core
        } else {
            b.size.min(b.core * (outer.len - outer.at))
        }
        .min(end - pos);
        b.outer_at = 0;
        b.used = false;
        b.outer_len = 1;
        b.chunk = b.transfer;
        if b.reduce {
            // A reduced operand's buffer covers the core once, so no chunk may be longer; what is
            // left of a range past whole cores goes with the next piece.
            b.outer_len = (b.transfer / b.core).max(1);
            b.chunk = b.transfer.min(b.core);
            b.transfer = b.chunk * b.outer_len;
        }
        b.chunk_end = pos + b.chunk;
        for (k, b) in b.ops.iter_mut().enumerate() {
            b.chunk_start = if b.needed { 0 } else { self.at[k] };
        }
        if b.transfer == 0 {
            return Ok(());
        }
        for (k, op) in self.ops.iter().enumerate().filter(|(_, op)| op.read) {
            for (from, to, _) in self.transfers(k)? {
                copyto(ArrayMut::alias(&to), &from, Casting::Unsafe, None)
                    .map_err(|e| cast_failure(e, op.array.dtype(), op.dtype))?;
            }
        }
        Ok(())
    }

    /// Stores what the buffers hold in the operands.
    fn store(&mut self) -> Result<()> {
        let Some(b) = self.buffers.as_ref().filter(|b| b.used && b.transfer > 0) else {
            return Ok(());
        };
        for (k, op) in self.ops.iter().enumerate().filter(|(_, op)| op.write) {
            for (to, from, first) in self.transfers(k)? {
                let mask = match self.mask {
                    Some(m) if op.masked => {
                        let outer = b.ops[k].reduce && b.ops[k].stride == 0;
                        Some(self.mask_at(m, first, from.len(), outer)?)
                    }
                    _ => None,
                };
                let mask = mask.map(|m| m.reshape(from.shape()).unwrap_or(m));
                copyto(ArrayMut::alias(&to), &from, Casting::Unsafe, mask.as_ref())
                    .map_err(|e| cast_failure(e, op.dtype, op.array.dtype()))?;
            }
        }
        Ok(())
    }

    /// `len` values of the mask operand from the element `first` of the piece on, or one for each
    /// chunk.
    fn mask_at(&self, m: usize, first: usize, len: usize, by_chunk: bool) -> Result<Array> {
        let b = &self.buffers.as_ref().expect("buffered").ops[m];
        let (from, start) = match &b.buffer {
            Some(b) => (b, 0),
            None => (&self.ops[m].array, self.at[m]),
        };
        let stride = if by_chunk { b.outer_stride } else { b.stride };
        let mask = from.view(start + first as isize * stride, &[len], &[stride])?;
        // Contiguous, so that it can take the shape of the block it masks.
        if mask.dtype() == DType::Bool {
            Ok(mask.try_copy(Order::C)?)
        } else {
            mask.astype(DType::Bool)
        }
    }

    /// The pairs of an operand's block and the part of its buffer that belongs to it, with where that
    /// starts, for the current piece. None if the operand is not buffered.
    fn transfers(&self, k: usize) -> Result<Vec<(Array, Array, usize)>> {
        let b = self.buffers.as_ref().expect("buffered");
        let (op, to) = (&self.ops[k], &b.ops[k]);
        let Some(buffer) = &to.buffer else {
            return Ok(Vec::new());
        };
        let item = op.dtype.size() as isize;
        let outer = self.axes[b.outer_dim].strides[k];
        if to.reduce && outer != 0 {
            let n = b.outer_len;
            return Ok(vec![(
                op.array.view(self.at[k], &[n], &[outer])?,
                buffer.view(0, &[n], &[item])?,
                0,
            )]);
        }
        let mut left = b.transfer;
        if to.reduce {
            left = left.min(b.core);
        }
        if to.single_stride && to.stride == 0 {
            left = 1;
        }
        let mut out = Vec::new();
        let (mut done, mut place) = (0, op.array.view(self.at[k], &[], &[])?);
        let mut at: Vec<usize> = self.axes.iter().map(|a| a.at).collect();
        while left > 0 {
            // The largest block from here on: whole inner axes, and some of the next one.
            let (mut dims, mut strides, mut count) = (Vec::new(), Vec::new(), 1);
            let mut d = 0;
            while d + 1 < self.axes.len() && at[d] == 0 && count * self.axes[d].len <= left {
                count *= self.axes[d].len;
                dims.push(self.axes[d].len);
                strides.push(self.axes[d].strides[k]);
                d += 1;
            }
            let part = (left / count).min(self.axes[d].len - at[d]);
            dims.push(part);
            strides.push(self.axes[d].strides[k]);
            dims.reverse();
            strides.reverse();
            count *= part;
            let piece = buffer.view(done as isize * item, &[count], &[item])?;
            out.push((
                place.view(0, &dims, &strides)?,
                piece.reshape(&dims).expect("contiguous"),
                done,
            ));
            left -= count;
            done += count;
            // On to the element after the block.
            let mut delta = 0;
            at[d] += part;
            delta += part as isize * self.axes[d].strides[k];
            while at[d] == self.axes[d].len && d + 1 < at.len() {
                delta -= at[d] as isize * self.axes[d].strides[k];
                at[d] = 0;
                d += 1;
                at[d] += 1;
                delta += self.axes[d].strides[k];
            }
            if left > 0 {
                place = place.view(delta, &[], &[])?;
            }
        }
        Ok(out)
    }

    /// Goes on to the next element, or chunk with an external loop. `false` at the end.
    pub fn advance(&mut self) -> Result<bool> {
        self.finished = self.finished || !self.step()?;
        Ok(!self.finished)
    }

    fn step(&mut self) -> Result<bool> {
        let chunks = self.flags & EXTERNAL_LOOP != 0;
        let Some(b) = &mut self.buffers else {
            self.pos += if chunks { self.axes[0].len } else { 1 };
            if self.pos >= self.range.1 {
                return Ok(false);
            }
            for axis in &mut self.axes[usize::from(chunks)..] {
                axis.at += 1;
                if axis.at < axis.len {
                    for (at, s) in self.at.iter_mut().zip(&axis.strides) {
                        *at += s;
                    }
                    break;
                }
                axis.at = 0;
                for (at, s) in self.at.iter_mut().zip(&axis.strides) {
                    *at -= (axis.len as isize - 1) * s;
                }
            }
            return Ok(true);
        };
        self.pos += if chunks { b.chunk } else { 1 };
        if self.pos < b.chunk_end {
            return Ok(true);
        }
        b.outer_at += 1;
        if b.outer_at < b.outer_len {
            for op in &mut b.ops {
                op.chunk_start += op.outer_stride;
            }
            b.chunk_end += b.chunk;
            return Ok(true);
        }
        self.store()?;
        if self.pos >= self.range.1 {
            self.empty_buffers();
            return Ok(false);
        }
        self.seek(self.pos);
        self.fill()?;
        Ok(true)
    }

    fn empty_buffers(&mut self) {
        if let Some(b) = &mut self.buffers {
            b.transfer = 0;
        }
    }

    /// Whether the iteration is over: there is no current element.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// An error if the iteration is over.
    pub fn check_current(&self) -> Result<()> {
        if self.finished {
            return Err(Error::value("Iterator is past the end"));
        }
        Ok(())
    }

    /// After a jump: an element is here unless the range is empty, and none was handed out.
    fn jumped(&mut self) {
        self.finished = self.range.0 >= self.range.1;
        self.started = false;
    }

    /// The current element of an operand as a 0-d array, or the current chunk as a 1-d one: a view
    /// of the operand or of its buffer.
    pub fn value(&mut self, iop: usize) -> Result<Array> {
        self.check_current()?;
        self.check_delayed()?;
        if let Some(b) = &mut self.buffers {
            b.used = true;
        }
        let op = &self.ops[iop];
        let (from, at, chunk, stride) = match &self.buffers {
            None => {
                let axis = &self.axes[0];
                (&op.array, self.at[iop], axis.len, axis.strides[iop])
            }
            Some(b) => {
                let o = &b.ops[iop];
                let into = (self.pos + b.chunk - b.chunk_end) as isize;
                let from = o.buffer.as_ref().unwrap_or(&op.array);
                (from, o.chunk_start + into * o.stride, b.chunk, o.stride)
            }
        };
        let mut value = match self.flags & EXTERNAL_LOOP {
            0 => from.view(at, &[], &[])?,
            _ => from.view(at, &[chunk], &[stride])?,
        };
        if !op.write {
            value.set_read_only();
        }
        Ok(value)
    }

    /// An error while the buffers wait for the first [`NdIter::reset`].
    pub fn check_delayed(&self) -> Result<()> {
        if self.delayed {
            return Err(Error::value(
                "Iterator construction used delayed buffer allocation, and no reset has been done \
                 yet",
            ));
        }
        Ok(())
    }

    /// Back to the first element (of the range).
    pub fn reset(&mut self) -> Result<()> {
        self.jumped();
        if std::mem::take(&mut self.delayed) {
            self.allocate_buffers()?;
        } else if let Some(b) = &self.buffers {
            let kept = b.chunk_end <= self.range.1 && b.transfer > 0 && b.outer_at == 0;
            if self.pos == self.range.0 && kept {
                return Ok(());
            }
            self.store()?;
        }
        self.seek(self.range.0);
        self.fill()
    }

    /// Starts again with the operands at other places: those of an outer iterator, see [`nested`].
    pub fn reset_at(&mut self, places: &[isize]) -> Result<()> {
        self.jumped();
        if std::mem::take(&mut self.delayed) {
            self.allocate_buffers()?;
        } else {
            self.store()?;
        }
        for ((at, place), base) in self.start_at.iter_mut().zip(places).zip(&self.base_offsets) {
            *at = place + base;
        }
        self.seek(self.range.0);
        self.fill()
    }

    /// How many bytes each operand is from its first element, for [`NdIter::reset_at`].
    pub fn places(&self) -> &[isize] {
        &self.at
    }

    /// The first and the end position of the elements iterated over.
    pub fn range(&self) -> (usize, usize) {
        self.range
    }

    /// Restricts the iteration to these positions, and starts again.
    pub fn set_range(&mut self, start: isize, end: isize) -> Result<()> {
        if self.flags & RANGED == 0 {
            return Err(Error::value(
                "Cannot call ResetToIterIndexRange on an iterator without requesting ranged \
                 iteration support in the constructor",
            ));
        }
        if start < 0 || end > self.size as isize {
            return Err(Error::value(format!(
                "Out-of-bounds range [{start}, {end}) passed to ResetToIterIndexRange"
            )));
        }
        if end < start {
            return Err(Error::value(format!(
                "Invalid range [{start}, {end}) passed to ResetToIterIndexRange"
            )));
        }
        // What the buffers hold was cut off at the old end.
        self.store()?;
        self.empty_buffers();
        self.range = (start as usize, end as usize);
        self.reset()
    }

    /// The position in the order of iteration.
    pub fn iter_index(&self) -> usize {
        self.pos
    }

    /// Goes to a position in the order of iteration.
    pub fn set_iter_index(&mut self, pos: isize) -> Result<()> {
        if self.flags & EXTERNAL_LOOP != 0 {
            return Err(Error::value(
                "Cannot call GotoIterIndex on an iterator which has the flag EXTERNAL_LOOP",
            ));
        }
        let pos = usize::try_from(pos).ok();
        let Some(pos) = pos.filter(|p| (self.range.0..self.range.1).contains(p)) else {
            return Err(Error::index(
                "Iterator GotoIterIndex called with an iterindex outside the iteration range.",
            ));
        };
        self.store()?;
        self.jumped();
        self.seek(pos);
        self.fill()
    }

    /// The index of the current element along each axis of the iterator.
    pub fn multi_index(&self) -> Result<Vec<usize>> {
        if !self.has_multi_index() {
            return Err(Error::value("Iterator is not tracking a multi-index"));
        }
        self.check_current()?;
        self.check_delayed()?;
        let mut index = vec![0; self.ndim];
        let mut rest = self.pos;
        for (i, axis) in self.axes.iter().enumerate().take(self.ndim) {
            let (to, back) = self.original(i);
            let at = rest % axis.len;
            rest /= axis.len;
            index[to] = if back { axis.len - 1 - at } else { at };
        }
        Ok(index)
    }

    /// Goes to the element with this index along each axis.
    pub fn set_multi_index(&mut self, index: &[isize]) -> Result<()> {
        if !self.has_multi_index() {
            return Err(Error::value("Iterator is not tracking a multi-index"));
        }
        if index.len() != self.ndim {
            return Err(Error::value("Wrong number of indices"));
        }
        if self.buffers.is_some() {
            return Err(Error::value(
                "Cannot call GotoMultiIndex on an iterator which is buffered",
            ));
        }
        let (mut pos, mut step) = (0, 1);
        for (i, axis) in self.axes.iter().enumerate().take(self.ndim) {
            let (from, back) = self.original(i);
            let Some(at) = usize::try_from(index[from]).ok().filter(|&i| i < axis.len) else {
                return Err(Error::index(
                    "Iterator GotoMultiIndex called with an out-of-bounds multi-index",
                ));
            };
            pos += step * if back { axis.len - 1 - at } else { at };
            step *= axis.len;
        }
        if !(self.range.0..self.range.1).contains(&pos) {
            return Err(Error::index(
                "Iterator GotoMultiIndex called with a multi-index outside the restricted iteration \
                 range",
            ));
        }
        self.jumped();
        self.seek(pos);
        Ok(())
    }

    /// The tracked C or F index of the current element.
    pub fn index(&self) -> Result<isize> {
        if !self.has_index() {
            return Err(Error::value("Iterator does not have an index"));
        }
        self.check_current()?;
        let mut rest = self.pos;
        Ok(self.axes.iter().fold(self.index_start, |sum, axis| {
            let at = rest % axis.len;
            rest /= axis.len;
            sum + at as isize * axis.index
        }))
    }

    /// Goes to the element with this C or F index.
    pub fn set_index(&mut self, index: isize) -> Result<()> {
        if !self.has_index() {
            return Err(Error::value("Iterator does not have an index"));
        }
        if self.buffers.is_some() {
            return Err(Error::value(
                "Cannot call GotoIndex on an iterator which is buffered",
            ));
        }
        let Some(index) = usize::try_from(index).ok().filter(|&i| i < self.size) else {
            return Err(Error::index(
                "Iterator GotoIndex called with an out-of-bounds index",
            ));
        };
        let (mut pos, mut step) = (0, 1);
        for axis in &self.axes {
            if axis.index != 0 {
                let at = index / axis.index.unsigned_abs() % axis.len;
                pos += step
                    * if axis.index < 0 {
                        axis.len - 1 - at
                    } else {
                        at
                    };
            }
            step *= axis.len;
        }
        if !(self.range.0..self.range.1).contains(&pos) {
            return Err(Error::index(
                "Iterator GotoIndex called with an index outside the restricted iteration range.",
            ));
        }
        self.jumped();
        self.seek(pos);
        Ok(())
    }

    /// Stops iterating over an axis, and starts again at its first element.
    pub fn remove_axis(&mut self, axis: isize) -> Result<()> {
        let refused = if !self.has_multi_index() {
            "may only be called if a multi-index is being tracked"
        } else if self.has_index() {
            "may not be called on an index is being tracked"
        } else if self.buffers.is_some() {
            "may not be called on a buffered iterator"
        } else {
            ""
        };
        if !refused.is_empty() {
            return Err(Error::Runtime(format!("Iterator RemoveAxis {refused}")));
        }
        let found = (0..self.ndim).find(|&i| self.original(i).0 as isize == axis);
        let Some(i) = found else {
            return Err(Error::value("axis out of bounds in iterator RemoveAxis"));
        };
        let gone = self.axes.remove(i);
        if self.perm.remove(i) < 0 {
            for (k, s) in gone.strides.iter().enumerate() {
                let back = (gone.len as isize - 1) * s;
                self.base_offsets[k] += back;
                self.start_at[k] += back;
            }
        }
        let from_last = (self.ndim - 1) as isize - axis;
        for p in &mut self.perm {
            if *p > from_last {
                *p -= 1;
            } else if *p < -1 - from_last {
                *p += 1;
            }
        }
        self.ndim -= 1;
        if self.ndim == 0 {
            self.axes.push(Axis {
                len: 1,
                strides: vec![0; self.ops.len()],
                index: 0,
                at: 0,
            });
        }
        self.size = self.axes.iter().map(|a| a.len).product();
        self.range.1 = self.size;
        self.reset()
    }

    /// Stops tracking the multi-index, which lets axes be joined, and starts again.
    pub fn remove_multi_index(&mut self) -> Result<()> {
        self.reset()?;
        if self.has_multi_index() {
            self.flags &= !MULTI_INDEX;
            if self.buffers.is_some() {
                // The buffers are laid out for the axes, so they are set up again.
                self.store()?;
                self.coalesce();
                self.set_up_buffers(self.buffersize);
                self.allocate_buffers()?;
                self.seek(self.range.0);
                self.fill()?;
            } else {
                self.coalesce();
                self.seek(self.range.0);
            }
        }
        Ok(())
    }

    /// Hands out chunks instead of elements from now on, and starts again.
    pub fn enable_external_loop(&mut self) -> Result<()> {
        if self.has_index() || self.has_multi_index() {
            return Err(Error::value(LOOP_WITH_INDEX));
        }
        if self.flags & RANGED != 0 && self.buffers.is_none() {
            return Err(Error::value(
                "Iterator flag EXTERNAL_LOOP cannot be used with ranged iteration unless buffering \
                 is also enabled",
            ));
        }
        self.flags |= EXTERNAL_LOOP;
        self.reset()
    }

    /// Another iterator at the same place, with buffers of its own.
    pub fn copy(&self) -> Result<NdIter> {
        let mut out = self.clone();
        if !self.delayed {
            out.allocate_buffers()?;
        }
        if self.buffers.as_ref().is_some_and(|b| b.transfer > 0) {
            out.seek(self.pos);
            out.fill()?;
        }
        Ok(out)
    }

    /// Stores the buffers and writes temporary copies back to their operands.
    pub fn close(&mut self) -> Result<()> {
        if !self.delayed {
            self.store()?;
            self.empty_buffers();
        }
        for op in &mut self.ops {
            if let Some(to) = op.writeback.take() {
                copyto(ArrayMut::alias(&to), &op.array, Casting::Unsafe, None)?;
            }
        }
        Ok(())
    }

    /// Whether [`NdIter::close`] has temporary copies to write back.
    pub fn has_writeback(&self) -> bool {
        self.ops.iter().any(|op| op.writeback.is_some())
    }

    /// The array used for an operand: the one given, an allocated one or a temporary copy.
    pub fn operand(&self, iop: usize) -> &Array {
        &self.ops[iop].array
    }

    /// An operand as the iterator walks it, one axis for each of the iterator's.
    pub fn view(&self, iop: usize) -> Result<Array> {
        if self.buffers.is_some() {
            return Err(Error::value(
                "cannot provide an iterator view when buffering is enabled",
            ));
        }
        let axes = || self.axes[..self.ndim].iter().rev();
        let shape: Vec<usize> = axes().map(|a| a.len).collect();
        let strides: Vec<isize> = axes().map(|a| a.strides[iop]).collect();
        let op = &self.ops[iop];
        let mut view = op.array.view(self.start_at[iop], &shape, &strides)?;
        if !op.write {
            view.set_read_only();
        }
        Ok(view)
    }

    /// The dtype that the values of an operand have.
    pub fn dtype(&self, iop: usize) -> DType {
        self.ops[iop].dtype
    }

    /// The length of each axis: as broadcast with a multi-index, else as the iterator walks them,
    /// innermost first.
    pub fn shape(&self) -> Vec<usize> {
        let mut shape: Vec<usize> = self.axes[..self.ndim].iter().map(|a| a.len).collect();
        if self.has_multi_index() {
            for (i, axis) in self.axes[..self.ndim].iter().enumerate() {
                shape[self.original(i).0] = axis.len;
            }
        }
        shape
    }

    pub fn ndim(&self) -> usize {
        self.ndim
    }

    /// The number of operands.
    pub fn nop(&self) -> usize {
        self.ops.len()
    }

    /// The number of elements to iterate over, without regard to the range.
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn is_writeable(&self, iop: usize) -> bool {
        self.ops[iop].write
    }

    pub fn has_index(&self) -> bool {
        self.flags & (C_INDEX | F_INDEX) != 0
    }

    pub fn has_multi_index(&self) -> bool {
        self.flags & MULTI_INDEX != 0
    }

    pub fn has_external_loop(&self) -> bool {
        self.flags & EXTERNAL_LOOP != 0
    }

    /// Whether the buffers wait for the first [`NdIter::reset`].
    pub fn is_delayed(&self) -> bool {
        self.delayed
    }
}

/// A cast that a buffer needs and that failed, naming both dtypes.
fn cast_failure(e: Error, from: DType, to: DType) -> Error {
    match e {
        Error::CastError { .. } => Error::CastError { from, to },
        e => e,
    }
}

/// Marks the operands to write to a copy of because another one reads the same memory.
fn mark_overlaps(drafts: &mut [Draft]) {
    for i in 0..drafts.len() {
        let Some(a) = drafts[i].spec.array.as_ref().filter(|_| drafts[i].write) else {
            continue;
        };
        let elementwise = |d: &Draft| d.spec.flags & OVERLAP_ASSUME_ELEMENTWISE != 0;
        let clash = drafts.iter().enumerate().any(|(j, other)| {
            let Some(b) = &other.spec.array else {
                return false;
            };
            if i == j || !other.read || other.force_copy {
                return false;
            }
            let same = elementwise(&drafts[i])
                && elementwise(other)
                && a.as_ptr() == b.as_ptr()
                && a.shape() == b.shape()
                && a.strides() == b.strides()
                && a.dtype() == b.dtype()
                && !may_overlap_itself(a);
            !same && a.shares_memory(b)
        });
        drafts[i].force_copy = clash;
    }
}

/// Iterators for nested loops, the outermost first. Whenever one moves, those inside it start
/// again at its element. A single iterator, as `nditer` gives, is one level.
///
/// ```
/// use numers::Array;
/// use numers::nditer::{IterOptions, OpSpec, nested};
///
/// let a = Array::from_vec(vec![1_i64, 2, 3, 4], &[2, 2])?;
/// let specs = vec![OpSpec::new(Some(a))];
/// // SAFETY: no slice of the operands is taken.
/// let mut its = unsafe { nested(specs, &[vec![0], vec![1]], &IterOptions::default()) }?;
/// let mut seen = Vec::new();
/// while its.next(0)? {
///     while its.next(1)? {
///         let v = its.level_mut(1)?.value(0)?;
///         seen.push(v.get_scalar(&[])?.to_f64().unwrap());
///     }
/// }
/// assert_eq!(seen, [1.0, 2.0, 3.0, 4.0]);
/// # Ok::<(), numers::Error>(())
/// ```
#[derive(Debug)]
pub struct Nested {
    /// `None` once closed.
    levels: Vec<Option<NdIter>>,
}

fn closed() -> Error {
    Error::value("Iterator is invalid")
}

impl From<NdIter> for Nested {
    fn from(it: NdIter) -> Self {
        Nested {
            levels: vec![Some(it)],
        }
    }
}

impl Nested {
    /// The number of levels.
    pub fn depth(&self) -> usize {
        self.levels.len()
    }

    /// The iterator of a level, unless it is closed.
    pub fn level(&self, k: usize) -> Result<&NdIter> {
        self.levels
            .get(k)
            .and_then(Option::as_ref)
            .ok_or_else(closed)
    }

    /// As [`Nested::level`]. Moves made through this leave the inner levels where they are: use
    /// [`Nested::moved`] for those.
    pub fn level_mut(&mut self, k: usize) -> Result<&mut NdIter> {
        self.levels
            .get_mut(k)
            .and_then(Option::as_mut)
            .ok_or_else(closed)
    }

    /// Lets `f` move the level `k` (a reset or a jump), and starts the levels inside it again.
    pub fn moved<T>(&mut self, k: usize, f: impl FnOnce(&mut NdIter) -> Result<T>) -> Result<T> {
        let out = f(self.level_mut(k)?)?;
        self.restart_inside(k)?;
        Ok(out)
    }

    fn restart_inside(&mut self, k: usize) -> Result<()> {
        for inner in k + 1..self.levels.len() {
            let places = self.level(inner - 1)?.places().to_vec();
            self.level_mut(inner)?.reset_at(&places)?;
        }
        Ok(())
    }

    /// [`NdIter::advance`] of the level `k`; the inner levels start again at the new element.
    pub fn advance(&mut self, k: usize) -> Result<bool> {
        let more = self.level_mut(k)?.advance()?;
        if more {
            self.restart_inside(k)?;
        }
        Ok(more)
    }

    /// For a `while` loop over the level `k`: the first call after a start stays at the first
    /// element, later ones advance. `false` once there is none.
    pub fn next(&mut self, k: usize) -> Result<bool> {
        // A closed level has nothing left, as in NumPy.
        let Some(it) = self.levels.get(k).and_then(Option::as_ref) else {
            return Ok(false);
        };
        if it.finished || it.started && !self.advance(k)? {
            return Ok(false);
        }
        self.level_mut(k)?.started = true;
        Ok(true)
    }

    /// [`NdIter::close`] of the level `k`, which is then gone; nothing if it was already.
    pub fn close(&mut self, k: usize) -> Result<()> {
        match self.levels.get_mut(k).and_then(Option::take) {
            Some(mut it) => it.close(),
            None => Ok(()),
        }
    }
}

/// `numpy.nested_iters`: iterators for nested loops, outermost first, each over the axes of the
/// operands in one of `axes`.
///
/// # Safety
/// As for [`NdIter::new`].
pub unsafe fn nested(
    specs: Vec<OpSpec>,
    axes: &[Vec<isize>],
    options: &IterOptions,
) -> Result<Nested> {
    if axes.len() < 2 {
        return Err(Error::value(
            "axes must have at least 2 entries for nested iteration",
        ));
    }
    let mut seen = [false; MAX_NDIM];
    for &axis in axes.iter().flatten() {
        match usize::try_from(axis).ok().and_then(|i| seen.get_mut(i)) {
            None => return Err(Error::value("An axis is out of bounds")),
            Some(s) if *s => return Err(Error::value("An axis is used more than once")),
            Some(s) => *s = true,
        }
    }
    let mut outer = specs;
    let mut inner_dtypes = vec![None; outer.len()];
    let mut inner_flags = Vec::with_capacity(outer.len());
    for (spec, inner) in outer.iter_mut().zip(&mut inner_dtypes) {
        if spec.array.is_some() {
            spec.flags &= !ALLOCATE;
        }
        let own = COPY | UPDATEIFCOPY | ALLOCATE;
        inner_flags.push(spec.flags & !own);
        // The innermost iterator casts in its buffers what the first one does not copy.
        if options.flags & BUFFERED != 0 && spec.flags & own == 0 {
            spec.flags &= !CONTIG;
            *inner = spec.dtype.take();
        }
    }
    let mut opts = IterOptions {
        flags: options.flags & !(EXTERNAL_LOOP | BUFFERED),
        buffersize: 0,
        shape: None,
        ..options.clone()
    };
    let mut iters: Vec<Option<NdIter>> = Vec::with_capacity(axes.len());
    for (level, own) in axes.iter().enumerate() {
        let last = level + 1 == axes.len();
        if last {
            opts.flags = options.flags & !COMMON_DTYPE;
            opts.buffersize = options.buffersize;
        }
        let specs = outer
            .iter()
            .enumerate()
            .map(|(k, s)| OpSpec {
                array: s.array.clone(),
                flags: if last { inner_flags[k] } else { s.flags },
                dtype: if last { inner_dtypes[k] } else { s.dtype },
                axes: match (s.flags & ALLOCATE != 0, level) {
                    // The outermost iterator allocates; the others stay on the same element.
                    (true, 0) => None,
                    (true, _) => Some(vec![-1; own.len()]),
                    (false, _) => Some(own.clone()),
                },
            })
            .collect();
        if level == 0 && outer.iter().all(|s| s.flags & ALLOCATE != 0) {
            opts.shape = Some(vec![-1; own.len()]);
        }
        // SAFETY: the caller's promise for `nested` covers each of its levels.
        let mut it = unsafe { NdIter::new(specs, &opts) }?;
        opts.shape = None;
        if level == 0 {
            for (k, spec) in outer.iter_mut().enumerate() {
                spec.array = Some(it.operand(k).clone());
                spec.flags &= !(COPY | UPDATEIFCOPY);
            }
            opts.flags &= !COMMON_DTYPE;
        }
        if let Some(Some(parent)) = iters.last() {
            it.reset_at(parent.places())?;
        }
        iters.push(Some(it));
    }
    Ok(Nested { levels: iters })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Scalar, promote_types};

    fn arange(shape: &[usize]) -> Array {
        let n: usize = shape.iter().product();
        Array::from_vec((0..n as i64).collect(), shape).unwrap()
    }

    fn op(array: Option<Array>, flags: u32, dtype: Option<DType>) -> OpSpec {
        OpSpec {
            array,
            flags,
            dtype,
            axes: None,
        }
    }

    fn options(flags: u32) -> IterOptions {
        IterOptions {
            flags,
            ..IterOptions::default()
        }
    }

    fn collect(it: &mut NdIter) -> Vec<Vec<f64>> {
        let mut out = Vec::new();
        if it.size() == 0 {
            return out;
        }
        loop {
            let v = it.value(0).unwrap().astype(DType::F64).unwrap();
            out.push(v.to_vec().unwrap());
            if !it.advance().unwrap() {
                return out;
            }
        }
    }

    #[test]
    fn walks_in_memory_order_and_joins_axes() {
        let a = arange(&[2, 3, 4]);
        let back = a.slice(1, 2, -1, 3).unwrap().permute(&[2, 0, 1]).unwrap();
        let mut it =
            unsafe { NdIter::new(vec![op(Some(back.clone()), READONLY, None)], &options(0)) }
                .unwrap();
        assert_eq!((it.ndim(), it.shape()), (1, vec![24]));
        let flat: Vec<f64> = collect(&mut it).concat();
        assert_eq!(flat, (0..24).map(f64::from).collect::<Vec<_>>());

        // The multi-index and the C index still count from the operand's first element.
        let flags = options(MULTI_INDEX | C_INDEX);
        let mut it =
            unsafe { NdIter::new(vec![op(Some(back.clone()), READONLY, None)], &flags) }.unwrap();
        loop {
            let at = it.multi_index().unwrap();
            assert_eq!(
                it.index().unwrap() as usize,
                (at[0] * 2 + at[1]) * 3 + at[2]
            );
            assert_eq!(
                back.get_scalar(&at).unwrap(),
                it.value(0).unwrap().get_scalar(&[]).unwrap()
            );
            if !it.advance().unwrap() {
                break;
            }
        }
        it.set_multi_index(&[3, 0, 1]).unwrap();
        assert_eq!(it.multi_index().unwrap(), [3, 0, 1]);
        it.set_index(5).unwrap();
        assert_eq!(it.multi_index().unwrap(), [0, 1, 2]);
    }

    /// Every buffer size gives the elements of the plain iteration, and writes all of them back.
    #[test]
    fn buffers_agree_with_plain_iteration() {
        let base = arange(&[4, 6, 5]);
        let views = [
            base.clone(),
            base.slice(2, 0, 2, 3).unwrap(),
            base.slice(1, 5, -2, 3).unwrap().t(),
        ];
        for a in &views {
            let mut plain =
                unsafe { NdIter::new(vec![op(Some(a.clone()), READONLY, None)], &options(0)) };
            let want = collect(plain.as_mut().unwrap()).concat();
            for buffersize in [0, 1, 2, 7, 16, 1000] {
                for extra in [0, EXTERNAL_LOOP, EXTERNAL_LOOP | GROW_INNER, RANGED] {
                    let opts = IterOptions {
                        buffersize,
                        ..options(BUFFERED | extra)
                    };
                    for dtype in [DType::I64, DType::F64] {
                        let spec = op(Some(a.clone()), READONLY, Some(dtype));
                        let mut it = unsafe { NdIter::new(vec![spec], &opts) }.unwrap();
                        assert_eq!(collect(&mut it).concat(), want);
                        if extra == RANGED {
                            it.set_range(7, 20).unwrap();
                            assert_eq!(collect(&mut it).concat(), want[7..20]);
                        }
                    }
                }
                let target = a.copy(Order::C);
                let opts = IterOptions {
                    buffersize,
                    casting: Casting::Unsafe,
                    ..options(BUFFERED | EXTERNAL_LOOP)
                };
                let spec = op(Some(target.clone()), READWRITE, Some(DType::F32));
                let mut it = unsafe { NdIter::new(vec![spec], &opts) }.unwrap();
                loop {
                    let v = it.value(0).unwrap();
                    v.update_each::<f32>(|x| *x = 2.0 * *x + 1.0).unwrap();
                    if !it.advance().unwrap() {
                        break;
                    }
                }
                a.for_each_scalar(|at, x| {
                    let got = target.get_scalar(at).unwrap().to_f64().unwrap();
                    assert_eq!(got, 2.0 * x.to_f64().unwrap() + 1.0);
                })
                .unwrap();
            }
        }
    }

    #[test]
    fn reduces_through_buffers() {
        let a = arange(&[4, 6, 5]).slice(2, 0, 2, 3).unwrap();
        for axis in 0..3_usize {
            for buffersize in [0, 1, 3, 5, 20, 40] {
                for extra in [0, EXTERNAL_LOOP] {
                    let map: Vec<isize> = (0..3)
                        .map(|i| match i {
                            i if i == axis => -1,
                            i => (i - usize::from(i > axis)) as isize,
                        })
                        .collect();
                    let mut dims = a.shape().to_vec();
                    dims.remove(axis);
                    let sum = Array::zeros(DType::F32, &dims, Order::C).unwrap();
                    let out = OpSpec {
                        array: Some(sum.clone()),
                        flags: READWRITE,
                        dtype: Some(DType::F64),
                        axes: Some(map),
                    };
                    let opts = IterOptions {
                        buffersize,
                        casting: Casting::SameKind,
                        ..options(BUFFERED | REDUCE_OK | extra)
                    };
                    let input = op(Some(a.clone()), READONLY, Some(DType::F64));
                    let mut it = unsafe { NdIter::new(vec![input, out], &opts) }.unwrap();
                    loop {
                        let (x, y) = (it.value(0).unwrap(), it.value(1).unwrap());
                        let n = x.len();
                        let at = |v: &Array, i| {
                            let s = v.strides().first().copied().unwrap_or(0);
                            v.view(i as isize * s, &[], &[]).unwrap()
                        };
                        for i in 0..n {
                            let (x, y) = (at(&x, i), at(&y, i));
                            let get = |v: &Array| v.get_scalar(&[]).unwrap().to_f64().unwrap();
                            let sum = get(&x) + get(&y);
                            y.write_scalar(&[], Scalar::F64(sum)).unwrap();
                        }
                        if !it.advance().unwrap() {
                            break;
                        }
                    }
                    let want = crate::reduce::reduce(
                        &a,
                        crate::reduce::Reduction::Sum,
                        Some(&[axis as isize]),
                        false,
                        0,
                    )
                    .unwrap();
                    assert_eq!(
                        sum.astype(DType::I64).unwrap().to_vec::<i64>(),
                        want.to_vec::<i64>(),
                        "axis {axis}, buffersize {buffersize}"
                    );
                }
            }
        }
    }

    #[test]
    fn allocates_copies_and_nests() {
        let a = arange(&[2, 3]).t();
        let b = Array::from_vec(vec![0.5_f32, 1.5], &[2]).unwrap();
        let specs = vec![
            op(Some(a.clone()), READONLY, None),
            op(Some(b.clone()), READONLY, None),
            op(None, WRITEONLY | ALLOCATE, None),
        ];
        let it = unsafe { NdIter::new(specs, &options(0)) }.unwrap();
        let out = it.operand(2);
        assert_eq!(out.shape(), [3, 2]);
        assert!(out.is_f_contiguous());
        let dtype = promote_types(DType::I64, DType::F32).unwrap();
        assert_eq!(out.dtype(), dtype);

        let opts = IterOptions {
            casting: Casting::Unsafe,
            ..options(0)
        };
        let spec = op(Some(b.clone()), READWRITE | UPDATEIFCOPY, Some(DType::I32));
        let mut it = unsafe { NdIter::new(vec![spec], &opts) }.unwrap();
        it.operand(0).write_scalar(&[0], Scalar::I32(9)).unwrap();
        assert!(it.has_writeback());
        assert_eq!(b.to_vec::<f32>().unwrap(), [0.5, 1.5]);
        it.close().unwrap();
        assert_eq!(b.to_vec::<f32>().unwrap(), [9.0, 1.0]);

        let x = arange(&[2, 3, 2]);
        let spec = vec![op(Some(x), READONLY, None)];
        let mut its = unsafe { nested(spec, &[vec![1], vec![2, 0]], &options(0)) }.unwrap();
        its.advance(0).unwrap();
        let inner = its.level_mut(1).unwrap();
        assert_eq!(collect(inner).concat(), [2.0, 3.0, 8.0, 9.0]);
        assert!(inner.is_finished() && !inner.advance().unwrap());
        assert!(inner.value(0).is_err());
        its.moved(0, NdIter::reset).unwrap();
        assert!(its.next(1).unwrap());
        its.close(1).unwrap();
        assert!(its.level(1).is_err());
    }

    #[test]
    fn default_op_flags_and_a_buffered_remove_multi_index() {
        let specs = vec![OpSpec::new(Some(arange(&[2, 3]))), OpSpec::new(None)];
        let flags = options(BUFFERED | DELAY_BUFALLOC | MULTI_INDEX);
        let mut it = unsafe { NdIter::new(specs, &flags) }.unwrap();
        assert!(!it.is_writeable(0) && it.is_writeable(1));
        it.reset().unwrap();
        it.remove_multi_index().unwrap();
        assert_eq!((it.ndim(), it.shape()), (1, vec![6]));
        assert_eq!(collect(&mut it).concat(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    /// A range that ends past whole cores of a reduction, but not on one.
    #[test]
    fn reduces_over_any_range() {
        let a = arange(&[2, 3, 2]);
        for axis in 0..3_usize {
            let mut dims = a.shape().to_vec();
            dims[axis] = 1;
            for (start, end, buffersize) in (0..12)
                .flat_map(|s| (s + 1..=12).map(move |e| (s, e)))
                .flat_map(|(s, e)| [0, 1, 3, 5].map(|b| (s, e, b)))
            {
                for extra in [0, EXTERNAL_LOOP] {
                    let sum = Array::zeros(DType::I64, &dims, Order::C).unwrap();
                    let opts = IterOptions {
                        buffersize,
                        ..options(BUFFERED | REDUCE_OK | RANGED | extra)
                    };
                    let out = op(Some(sum.clone()), READWRITE, None);
                    let specs = vec![op(Some(a.clone()), READONLY, None), out];
                    let mut it = unsafe { NdIter::new(specs, &opts) }.unwrap();
                    it.set_range(start, end).unwrap();
                    loop {
                        let (x, y) = (it.value(0).unwrap(), it.value(1).unwrap());
                        let step = |v: &Array| v.strides().first().copied().unwrap_or(0);
                        for i in 0..x.len() as isize {
                            let x = x.view(i * step(&x), &[], &[]).unwrap();
                            let y = y.view(i * step(&y), &[], &[]).unwrap();
                            let get = |v: &Array| v.get_scalar(&[]).unwrap().to_f64().unwrap();
                            let total = (get(&x) + get(&y)) as i64;
                            y.write_scalar(&[], Scalar::I64(total)).unwrap();
                        }
                        if !it.advance().unwrap() {
                            break;
                        }
                    }
                    it.close().unwrap();
                    // In C order the range is positions start..end of `a`, which is its values.
                    let step: usize = a.shape()[axis + 1..].iter().product();
                    let mut want = vec![0; 12 / a.shape()[axis]];
                    for v in start as usize..end as usize {
                        let outer = v / (step * a.shape()[axis]);
                        want[outer * step + v % step] += v as i64;
                    }
                    assert_eq!(
                        sum.to_vec::<i64>().unwrap(),
                        want,
                        "axis {axis}, range {start}..{end}, buffersize {buffersize}"
                    );
                }
            }
        }
    }
}
