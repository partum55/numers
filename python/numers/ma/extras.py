"""``numpy.ma.extras`` on the Rust core: statistics, set operations and stacking of masked arrays."""

import itertools as _it

import numers as np
from numers import _numers as _n

from . import core as ma
from .core import (
    MaskedArray,
    _new,
    _out,
    _rm,
    asanyarray,
    concatenate,
    dot,
    filled,
    getdata,
    getmask,
    getmaskarray,
    masked,
    masked_array,
    nomask,
)

__all__ = [
    "apply_along_axis",
    "apply_over_axes",
    "atleast_1d",
    "atleast_2d",
    "atleast_3d",
    "average",
    "clump_masked",
    "clump_unmasked",
    "column_stack",
    "compress_cols",
    "compress_nd",
    "compress_rowcols",
    "compress_rows",
    "corrcoef",
    "count_masked",
    "cov",
    "diagflat",
    "dot",
    "dstack",
    "ediff1d",
    "flatnotmasked_contiguous",
    "flatnotmasked_edges",
    "hsplit",
    "hstack",
    "in1d",
    "intersect1d",
    "isin",
    "mask_cols",
    "mask_rowcols",
    "mask_rows",
    "masked_all",
    "masked_all_like",
    "median",
    "mr_",
    "ndenumerate",
    "notmasked_contiguous",
    "notmasked_edges",
    "polyfit",
    "row_stack",
    "setdiff1d",
    "setxor1d",
    "stack",
    "union1d",
    "unique",
    "vander",
    "vstack",
]


def count_masked(arr, axis=None):
    """How many elements of ``arr`` are masked along ``axis``."""
    return getmaskarray(arr).sum(axis)


def masked_all(shape, dtype=float):
    """An array of ``shape`` with every element masked."""
    return masked_array(np.empty(shape, dtype), mask=np.ones(shape, dtype=bool))


def masked_all_like(arr):
    """An array like ``arr`` with every element masked."""
    a = getdata(arr)
    return masked_array(np.empty_like(a), mask=np.ones(a.shape, dtype=bool))


# Stacking ---------------------------------------------------------------------------------------------


def _one(f):
    """``f`` of the data and of the mask of one array."""
    def g(*arys):
        res = [asanyarray(a)._map(f) for a in arys]
        return res[0] if len(res) == 1 else res
    g.__name__ = f.__name__
    g.__doc__ = f"``numers.{f.__name__}`` of masked arrays."
    return g


atleast_1d = _one(np.atleast_1d)
atleast_2d = _one(np.atleast_2d)
atleast_3d = _one(np.atleast_3d)
diagflat = _one(np.diagflat)


def _joiner(mode):
    def f(tup, axis=0):
        return ma._join(list(tup), mode, axis)
    f.__name__ = mode
    f.__doc__ = f"``numers.{mode}`` of masked arrays."
    return f


vstack = row_stack = _joiner("vstack")
hstack = _joiner("hstack")
dstack = _joiner("dstack")
column_stack = _joiner("column_stack")


def stack(arrays, axis=0, out=None):
    """The masked arrays joined along a new ``axis``."""
    return ma._join(list(arrays), "stack", axis)


def hsplit(ary, indices_or_sections):
    """``ary`` split into columns."""
    # NumPy's ma.hsplit stacks the pieces into one masked array.
    a = asanyarray(ary)
    data = np.hsplit(a._data, indices_or_sections)
    return masked_array(data, mask=np.hsplit(getmaskarray(a), indices_or_sections))


# Statistics -------------------------------------------------------------------------------------------


def average(a, axis=None, weights=None, returned=False, *, keepdims=False):
    """The weighted average of the unmasked elements along ``axis``; with ``returned`` also the sum of the
    weights."""
    a = asanyarray(a)
    w = None if weights is None else getdata(filled(weights, 0) if isinstance(weights, MaskedArray) else weights)
    if isinstance(weights, MaskedArray) and weights._mask is not nomask:
        a = masked_array(a, mask=np.logical_or(getmaskarray(a), np.broadcast_to(weights._mask, a.shape)))
    if isinstance(axis, tuple):
        raise NotImplementedError("numers.ma.average over a tuple of axes")
    d, m, wsum = _n._ma_average(a._data, _rm(a._mask), axis, w, keepdims)
    avg = _out(d, m)
    if not returned:
        return avg
    if wsum.shape != d.shape:
        wsum = np.broadcast_to(wsum, d.shape).copy()
    return avg, (wsum[()] if wsum.ndim == 0 else wsum)


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    """The median of the unmasked elements along ``axis``."""
    ma._no_out(out)
    a = asanyarray(a)
    d, m = _n._ma_median(a._data, _rm(a._mask), axis, keepdims)
    return _out(d, m)


def cov(x, y=None, rowvar=True, bias=False, allow_masked=True, ddof=None):
    """The covariance matrix over the pairs of unmasked observations."""
    if ddof is not None and ddof != int(ddof):
        raise ValueError("ddof must be an integer")
    if ddof is None:
        ddof = 0 if bias else 1
    x = asanyarray(x)
    y = None if y is None else asanyarray(y)
    if not allow_masked and (ma.is_masked(x) or (y is not None and ma.is_masked(y))):
        raise ValueError("Cannot process masked data.")
    r = _n._ma_cov((x._data, _rm(x._mask)), None if y is None else (y._data, _rm(y._mask)), rowvar, int(ddof))
    return _new(*r)


def corrcoef(x, y=None, rowvar=True, bias=None, allow_masked=True, ddof=None):
    """The Pearson correlation coefficients over the pairs of unmasked observations."""
    x = asanyarray(x)
    y = None if y is None else asanyarray(y)
    if not allow_masked and (ma.is_masked(x) or (y is not None and ma.is_masked(y))):
        raise ValueError("Cannot process masked data.")
    r = _n._ma_cov((x._data, _rm(x._mask)), None if y is None else (y._data, _rm(y._mask)), rowvar, 1, True)
    if r is None:
        return masked
    return _new(*r)


def polyfit(x, y, deg, rcond=None, full=False, w=None, cov=False):
    """``numers.polyfit`` over the points where neither ``x`` nor ``y`` (nor ``w``) is masked."""
    x, y = asanyarray(x), asanyarray(y)
    m = getmask(x)
    if y.ndim == 1:
        m = ma.mask_or(m, getmask(y))
    elif y.ndim == 2:
        my = getmask(mask_rows(y))
        if my is not nomask:
            m = ma.mask_or(m, my[:, 0])
    else:
        raise TypeError("Expected a 1D or 2D array for y!")
    if w is not None:
        w = asanyarray(w)
        if w.ndim != 1:
            raise TypeError("expected a 1-d array for weights")
        if w.shape[0] != y.shape[0]:
            raise TypeError("expected w and y to have the same length")
        m = ma.mask_or(m, getmask(w))
    if m is not nomask:
        keep = np.logical_not(m)
        return np.polyfit(x._data[keep], y._data[keep], deg, rcond, full,
                          None if w is None else w._data[keep], cov)
    return np.polyfit(x._data, y._data, deg, rcond, full, None if w is None else w._data, cov)


def vander(x, n=None):
    """The Vandermonde matrix of ``x``, rows of masked elements zero."""
    v = np.vander(getdata(x), n)
    m = getmask(x)
    if m is not nomask:
        v[m] = 0
    return v


# Masked rows and columns ------------------------------------------------------------------------------


def compress_nd(x, axis=None):
    """``x`` without the indices along ``axis`` (all axes when ``None``) where any element is masked."""
    x = asanyarray(x)
    if isinstance(axis, int):
        axis = (axis,)
    return _n._ma_compress_nd(x._data, _rm(x._mask), axis)


def compress_rowcols(x, axis=None):
    """A 2-d ``x`` without the rows and/or columns that have a masked element."""
    if asanyarray(x).ndim != 2:
        raise NotImplementedError("compress_rowcols works for 2D arrays only.")
    return compress_nd(x, axis)


def compress_rows(a):
    """A 2-d ``a`` without the rows that have a masked element."""
    return compress_rowcols(a, 0)


def compress_cols(a):
    """A 2-d ``a`` without the columns that have a masked element."""
    return compress_rowcols(a, 1)


def mask_rowcols(a, axis=None):
    """A 2-d ``a`` with whole rows and/or columns masked where an element is."""
    a = asanyarray(a)
    return _new(*_n._ma_mask_rowcols(a._data, _rm(a._mask), axis), a)


def mask_rows(a, axis=None):
    """A 2-d ``a`` with every row that has a masked element masked."""
    return mask_rowcols(a, 0)


def mask_cols(a, axis=None):
    """A 2-d ``a`` with every column that has a masked element masked."""
    return mask_rowcols(a, 1)


# Runs of masked elements ------------------------------------------------------------------------------


def _slices(mask, value):
    return [slice(s, e) for s, e in _n._ma_runs(mask, value)]


def flatnotmasked_edges(a):
    """The first and last flat indices of unmasked elements, ``None`` if all are masked."""
    m = getmask(a)
    if m is nomask or not m.any():
        return np.array([0, np.size(getdata(a)) - 1])
    kept = np.flatnonzero(np.logical_not(m))
    return kept[[0, -1]] if len(kept) else None


def notmasked_edges(a, axis=None):
    """The indices of the first and last unmasked elements along ``axis``."""
    a = asanyarray(a)
    if axis is None or a.ndim == 1:
        return flatnotmasked_edges(a)
    m = getmaskarray(a)
    idx = [masked_array(i, mask=m) for i in np.indices(a.shape)]
    return [tuple(i.min(axis).compressed() for i in idx), tuple(i.max(axis).compressed() for i in idx)]


def flatnotmasked_contiguous(a):
    """The slices of the runs of unmasked elements of the flat ``a``."""
    m = getmask(a)
    if m is nomask:
        return [slice(0, np.size(getdata(a)))]
    return _slices(m, False)


def notmasked_contiguous(a, axis=None):
    """The slices of the runs of unmasked elements along ``axis`` of a 2-d ``a``."""
    a = asanyarray(a)
    if axis is None or a.ndim == 1:
        return flatnotmasked_contiguous(a)
    if a.ndim > 2:
        raise NotImplementedError("Currently limited to at most 2D array.")
    other = (axis + 1) % 2
    out = []
    for i in range(a.shape[other]):
        key = (i, slice(None)) if other == 0 else (slice(None), i)
        out.append(flatnotmasked_contiguous(a[key]))
    return out


def clump_unmasked(a):
    """The slices of the runs of unmasked elements of a 1-d ``a``."""
    m = getmask(a)
    if m is nomask:
        return [slice(0, np.size(getdata(a)))]
    return _slices(m, False)


def clump_masked(a):
    """The slices of the runs of masked elements of a 1-d ``a``."""
    m = getmask(a)
    if m is nomask:
        return []
    return _slices(m, True)


# Set operations ---------------------------------------------------------------------------------------


def unique(ar1, return_index=False, return_inverse=False):
    """The sorted unique elements; all masked elements are one masked element, last."""
    a = asanyarray(ar1).ravel()
    perm = a.argsort(kind="stable")
    aux = a[perm]
    if a.size == 0:
        flag = np.zeros(0, dtype=bool)
    else:
        flag = np.concatenate([np.ones(1, dtype=bool), getdata(aux[1:] != aux[:-1])])
    out = aux[flag]
    if not (return_index or return_inverse):
        return out
    res = [out]
    if return_index:
        res.append(perm[flag])
    if return_inverse:
        inv = np.empty(a.shape, dtype=np.int64)
        inv[perm] = np.cumsum(flag) - 1
        res.append(inv)
    return tuple(res)


def intersect1d(ar1, ar2, assume_unique=False):
    """The sorted elements in both; masked counts as one value."""
    if assume_unique:
        aux = concatenate((asanyarray(ar1).ravel(), asanyarray(ar2).ravel()))
    else:
        aux = concatenate((unique(ar1), unique(ar2)))
    aux.sort()
    return aux[:-1][getdata(aux[1:] == aux[:-1])]


def setxor1d(ar1, ar2, assume_unique=False):
    """The sorted elements in exactly one of the two."""
    if not assume_unique:
        ar1, ar2 = unique(ar1), unique(ar2)
    aux = concatenate((asanyarray(ar1).ravel(), asanyarray(ar2).ravel()))
    if aux.size == 0:
        return aux
    aux.sort()
    auxf = aux.filled()
    flag = np.concatenate([np.ones(1, dtype=bool), auxf[1:] != auxf[:-1], np.ones(1, dtype=bool)])
    return aux[flag[1:] == flag[:-1]]


def in1d(ar1, ar2, assume_unique=False, invert=False):
    """Whether each element of the flat ``ar1`` is in ``ar2``; masked counts as one value."""
    if not assume_unique:
        ar1, rev_idx = unique(ar1, return_inverse=True)
        ar2 = unique(ar2)
    ar1, ar2 = asanyarray(ar1).ravel(), asanyarray(ar2).ravel()
    ar = concatenate((ar1, ar2))
    order = ar.argsort(kind="stable")
    sar = ar[order]
    same = sar[1:] != sar[:-1] if invert else sar[1:] == sar[:-1]
    flag = concatenate((same, masked_array([invert])))
    indx = order.argsort(kind="stable")[:len(ar1)]
    return flag[indx] if assume_unique else flag[indx][rev_idx]


def isin(element, test_elements, assume_unique=False, invert=False):
    """``in1d`` in the shape of ``element``."""
    element = asanyarray(element)
    return in1d(element, test_elements, assume_unique, invert).reshape(element.shape)


def union1d(ar1, ar2):
    """The sorted elements in either."""
    return unique(concatenate((asanyarray(ar1).ravel(), asanyarray(ar2).ravel())))


def setdiff1d(ar1, ar2, assume_unique=False):
    """The sorted unique elements of ``ar1`` not in ``ar2``."""
    if assume_unique:
        ar1 = asanyarray(ar1).ravel()
    else:
        ar1, ar2 = unique(ar1), unique(ar2)
    return ar1[getdata(in1d(ar1, ar2, assume_unique=True, invert=True))]


def ediff1d(arr, to_end=None, to_begin=None):
    """The differences of consecutive elements of the flat ``arr``."""
    a = asanyarray(arr).ravel()
    ed = a[1:] - a[:-1]
    arrays = [ed]
    if to_begin is not None:
        arrays.insert(0, asanyarray(to_begin).ravel())
    if to_end is not None:
        arrays.append(asanyarray(to_end).ravel())
    return hstack(arrays) if len(arrays) > 1 else ed


# Iteration and application ----------------------------------------------------------------------------


def apply_along_axis(func1d, axis, arr, *args, **kwargs):
    """``func1d`` of each 1-d slice of ``arr`` along ``axis``, the results stacked."""
    arr = asanyarray(arr)
    nd = arr.ndim
    axis = axis % nd
    moved = arr.transpose(tuple(i for i in range(nd) if i != axis) + (axis,))
    outer_shape = moved.shape[:-1]
    res = [asanyarray(func1d(moved[idx], *args, **kwargs)) for idx in _it.product(*map(range, outer_shape))]
    if not res:
        raise ValueError("Cannot apply_along_axis when any iteration dimensions are 0")
    out = ma._join(res, "stack", 0)
    out = out.reshape(outer_shape + res[0].shape)
    if res[0].ndim == 0:
        return out
    k = len(outer_shape)
    order = list(range(k))
    order[axis:axis] = range(k, k + res[0].ndim)
    return out.transpose(tuple(order))


def apply_over_axes(func, a, axes):
    """``func(a, axis)`` over each of ``axes`` in turn, keeping the dimensions."""
    val = asanyarray(a)
    for axis in np.atleast_1d(np.asarray(axes)).tolist():
        axis = axis % val.ndim
        res = func(val, axis)
        res = asanyarray(res)
        if res.ndim == val.ndim:
            val = res
        elif res.ndim == val.ndim - 1:
            val = ma.expand_dims(res, axis)
        else:
            raise ValueError("function is not returning an array of the correct shape")
    return val


class ndenumerate:
    """``(index, value)`` of each element; masked ones skipped, or given as ``masked`` without
    ``compressed``."""

    def __init__(self, arr, compressed=True):
        self._arr = asanyarray(arr)
        self._compressed = compressed

    def __iter__(self):
        a = self._arr
        m = getmaskarray(a)
        for idx in _it.product(*map(range, a.shape)):
            if m[idx]:
                if not self._compressed:
                    yield idx, masked
            else:
                yield idx, a._data[idx]


class _MaskedRConcatenator:
    """``mr_``: ``numers.r_`` for masked arrays."""

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        parts = []
        for k in key:
            if isinstance(k, slice):
                parts.append(masked_array(np.r_[k]))
            elif isinstance(k, str):
                raise NotImplementedError("numers.ma.mr_ with a string directive")
            else:
                parts.append(atleast_1d(k))
        return concatenate(parts, 0)

    def __len__(self):
        return 0


mr_ = _MaskedRConcatenator()
