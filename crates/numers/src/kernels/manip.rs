//! Array manipulation kernels: padding, resizing, trimming, diagonals, indexing along an axis,
//! index raveling/unraveling, and bit packing.

/// Boundary mode for `pad`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadMode {
    Constant,
    Edge,
    Reflect,
    Symmetric,
    Wrap,
    /// The largest element of the axis, or of `stat_length` elements at that edge.
    Maximum,
    /// Like `Maximum`, with the mean.
    Mean,
    /// Like `Maximum`, with the median.
    Median,
    /// Like `Maximum`, with the smallest element.
    Minimum,
    /// Evenly spaced from an end value to the edge.
    LinearRamp,
    /// Unspecified values.
    Empty,
}

/// Bounds-handling mode for index conversion (`ravel_multi_index`, `put`, `choose`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexMode {
    Raise,
    Wrap,
    Clip,
}

/// Bit ordering inside packed bytes for `packbits` and `unpackbits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitOrder {
    Big,
    Little,
}

/// Error returned when an index coordinate is out of bounds under [`IndexMode::Raise`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexError;

/// Maps an output coordinate `i` along an axis padded with `before` elements from `0..len`.
///
/// Returns `None` for padded positions in [`PadMode::Constant`] or when mirroring an empty axis.
pub fn pad_coord(i: usize, before: usize, len: usize, mode: PadMode) -> Option<usize> {
    if i >= before && i - before < len {
        return Some(i - before);
    }
    if len == 0 {
        return None;
    }
    let rel = i as isize - before as isize;
    match mode {
        PadMode::Constant
        | PadMode::Maximum
        | PadMode::Mean
        | PadMode::Median
        | PadMode::Minimum
        | PadMode::LinearRamp
        | PadMode::Empty => None,
        PadMode::Edge => Some(if rel < 0 { 0 } else { len - 1 }),
        PadMode::Reflect => {
            if len == 1 {
                Some(0)
            } else {
                let period = (2 * (len - 1)) as isize;
                let d = rel.rem_euclid(period) as usize;
                Some(if d < len { d } else { 2 * (len - 1) - d })
            }
        }
        PadMode::Symmetric => {
            let period = (2 * len) as isize;
            let d = rel.rem_euclid(period) as usize;
            Some(if d < len { d } else { 2 * len - 1 - d })
        }
        PadMode::Wrap => Some(rel.rem_euclid(len as isize) as usize),
    }
}

/// Computes `(out_shape, out_byte_strides, start_byte_offset)` for `diagonal`.
///
/// Returns `None` if `axis1 == axis2` or axes are out of bounds for `shape.len() >= 2`.
pub fn diagonal_layout(
    shape: &[usize],
    byte_strides: &[isize],
    offset: isize,
    axis1: usize,
    axis2: usize,
) -> Option<(Vec<usize>, Vec<isize>, isize)> {
    let ndim = shape.len();
    if ndim < 2 || axis1 >= ndim || axis2 >= ndim || axis1 == axis2 {
        return None;
    }
    let n1 = shape[axis1] as isize;
    let n2 = shape[axis2] as isize;
    let diag_len = if offset >= 0 {
        (n2 - offset).min(n1).max(0) as usize
    } else {
        (n1 + offset).min(n2).max(0) as usize
    };
    let byte_offset = if diag_len == 0 {
        0
    } else if offset >= 0 {
        offset * byte_strides[axis2]
    } else {
        (-offset) * byte_strides[axis1]
    };
    let mut new_shape = Vec::with_capacity(ndim - 1);
    let mut new_strides = Vec::with_capacity(ndim - 1);
    for d in 0..ndim {
        if d != axis1 && d != axis2 {
            new_shape.push(shape[d]);
            new_strides.push(byte_strides[d]);
        }
    }
    new_shape.push(diag_len);
    new_strides.push(byte_strides[axis1] + byte_strides[axis2]);
    Some((new_shape, new_strides, byte_offset))
}

/// Normalizes coordinate `i` along an axis of length `len` according to `mode`.
pub fn resolve_index(
    i: i64,
    len: usize,
    mode: IndexMode,
) -> core::result::Result<usize, IndexError> {
    if len == 0 {
        return Err(IndexError);
    }
    match mode {
        IndexMode::Raise => {
            if i < 0 || i as usize >= len {
                Err(IndexError)
            } else {
                Ok(i as usize)
            }
        }
        IndexMode::Wrap => Ok(i.rem_euclid(len as i64) as usize),
        IndexMode::Clip => Ok(i.clamp(0, len as i64 - 1) as usize),
    }
}

/// Converts multi-dimensional coordinate arrays into flat linear indices; `modes` repeats over the
/// axes.
pub fn ravel_multi_index_raw(
    multi_index: &[&[i64]],
    dims: &[usize],
    modes: &[IndexMode],
    f_order: bool,
    out: &mut [i64],
) -> core::result::Result<(), IndexError> {
    if multi_index.len() != dims.len() || dims.is_empty() || modes.is_empty() {
        return Err(IndexError);
    }
    let n = out.len();
    let ndim = dims.len();
    // NumPy refuses dims whose size does not fit in `intp`.
    dims.iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(IndexError)?;
    let mut strides = vec![1usize; ndim];
    if f_order {
        for d in 1..ndim {
            strides[d] = strides[d - 1].checked_mul(dims[d - 1]).ok_or(IndexError)?;
        }
    } else {
        for d in (0..ndim - 1).rev() {
            strides[d] = strides[d + 1].checked_mul(dims[d + 1]).ok_or(IndexError)?;
        }
    }
    for (k, slot) in out.iter_mut().enumerate().take(n) {
        let mut flat = 0usize;
        for d in 0..ndim {
            let coord = resolve_index(multi_index[d][k], dims[d], modes[d % modes.len()])?;
            flat += coord * strides[d];
        }
        *slot = flat as i64;
    }
    Ok(())
}

/// Converts flat linear indices into multi-dimensional coordinate columns.
pub fn unravel_index_raw(
    indices: &[i64],
    shape: &[usize],
    f_order: bool,
    outs: &mut [Vec<i64>],
) -> core::result::Result<(), IndexError> {
    if shape.len() != outs.len() {
        return Err(IndexError);
    }
    let total: usize = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(IndexError)?;
    for col in outs.iter_mut() {
        col.clear();
        col.reserve(indices.len());
    }
    for &idx in indices {
        if idx < 0 || idx as usize >= total {
            return Err(IndexError);
        }
        let mut rem = idx as usize;
        if f_order {
            for (d, &dim) in shape.iter().enumerate() {
                outs[d].push((rem % dim) as i64);
                rem /= dim;
            }
        } else {
            for (d, &dim) in shape.iter().enumerate().rev() {
                outs[d].push((rem % dim) as i64);
                rem /= dim;
            }
        }
    }
    Ok(())
}
