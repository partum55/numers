"""``numpy.ma.extras`` on the Rust core: statistics, set operations and stacking of masked arrays."""

import builtins as _b
import itertools as _it
import warnings as _warnings

import numers as np
from numers import _numers as _n

from . import core as ma
from .core import (
    MAError,
    _new,
    _NoValue,
    _out,
    _pair,
    _rm,
    _signature,
    asanyarray,
    asarray,
    dot,
    getdata,
    getmask,
    getmaskarray,
    make_mask_descr,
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
    "unwrap",
    "vander",
    "vstack",
]


def count_masked(arr, axis=None):
    """How many elements of ``arr`` are masked along ``axis``."""
    return getmaskarray(arr).sum(axis)


def masked_all(shape, dtype=float):
    """An array of ``shape`` with every element masked."""
    return masked_array(np.empty(shape, dtype), mask=np.ones(shape, dtype=make_mask_descr(dtype)))


def masked_all_like(arr):
    """An array like ``arr`` with every element masked."""
    d = np.empty_like(getdata(arr))
    return _new(d, np.ones(d.shape, dtype=make_mask_descr(d.dtype)))


# Stacking ---------------------------------------------------------------------------------------------


def _one(f, text):
    """``f`` of the data and of the mask of one array."""
    def g(*arys, **kwargs):
        if text != "(*arys)":
            arys, args = arys[:1], arys[1:]
        else:
            args = ()
        res = []
        for a in arys:
            r = masked_array(f(np.asarray(a), *args, **kwargs), mask=f(getmaskarray(a), *args, **kwargs))
            res.append(r)
        return res[0] if len(res) == 1 else tuple(res)
    return _signature(text, g, f.__name__, f"``numers.{f.__name__}`` of masked arrays.")


atleast_1d = _one(np.atleast_1d, "(*arys)")
atleast_2d = _one(np.atleast_2d, "(*arys)")
atleast_3d = _one(np.atleast_3d, "(*arys)")
diagflat = _one(np.diagflat, "(v, k=0)")
# NumPy's ma.hsplit stacks the pieces into one masked array.
hsplit = _one(np.hsplit, "(ary, indices_or_sections)")


def _joiner(mode, text):
    def f(tup, axis=0, out=None, *, dtype=None, casting="same_kind"):
        r = ma._join([asanyarray(a) for a in tup], mode, axis)
        if r._mask is nomask:
            r._mask = np.zeros(r.shape, dtype=make_mask_descr(r.dtype))
        if dtype is not None:
            if not np.can_cast(r.dtype, dtype, casting):
                raise TypeError(f"Cannot cast array data from {r.dtype!r} to {np.dtype(dtype)!r} according to the rule "
                                f"{casting!r}")
            r = r.astype(dtype)
        return r if out is None else ma._into(out, r._data, r._mask, "sum")
    return _signature(text, f, mode, f"``numers.{mode}`` of masked arrays.")


vstack = row_stack = _joiner("vstack", "(tup, *, dtype=None, casting='same_kind')")
hstack = _joiner("hstack", "(tup, *, dtype=None, casting='same_kind')")
dstack = _joiner("dstack", "(tup)")
column_stack = _joiner("column_stack", "(tup)")
stack = _joiner("stack", "(arrays, axis=0, out=None, *, dtype=None, casting='same_kind')")


# Statistics -------------------------------------------------------------------------------------------


def average(a, axis=None, weights=None, returned=False, *, keepdims=_NoValue):
    """The weighted average of the unmasked elements along ``axis``; with ``returned`` also the sum of the
    weights."""
    a = asarray(a)
    w = None if weights is None else _pair(asarray(weights))
    avg, wsum = _n._ma_average(a._data, _rm(a._mask), axis, w, ma._flag(keepdims))
    if not returned:
        return _out(*avg)
    return _out(*avg), wsum[0][()] if weights is None else _out(*wsum)


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    """The median of the unmasked elements along ``axis``."""
    if not hasattr(a, "mask"):
        r = np.median(getdata(a), axis=axis, out=out, overwrite_input=overwrite_input, keepdims=keepdims)
        return masked_array(r, copy=False) if isinstance(r, np.Array) and r.ndim and out is None else r
    d, m = _n._ma_median(a._data, _rm(a._mask), axis, keepdims)
    if a.size == 0:
        _warnings.warn("Mean of empty slice.", RuntimeWarning, stacklevel=2)
        d, m = np.full(d.shape, np.nan, dtype=d.dtype), None
    if out is not None:
        return ma._into(out, d, m, "mean")
    if keepdims and d.size == 1 and a.ndim > 1 and not (m is not None and m.any()):
        return d  # NumPy gives the shape back to a scalar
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


def corrcoef(x, y=None, rowvar=True, allow_masked=True):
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
    (px, py), pw = _n._ma_fit_points(*(None if a is None else _pair(asarray(a)) for a in (x, y, w)))
    return np.polyfit(px, py, deg, rcond, full, pw, cov)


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
    if x._mask is not nomask and x._mask.all():
        return np.array([])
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


def _no_axis(axis):
    if axis is not _NoValue:
        _warnings.warn("The axis argument has always been ignored, in future passing it will raise TypeError",
                       DeprecationWarning, stacklevel=3)


def mask_rows(a, axis=_NoValue):
    """A 2-d ``a`` with every row that has a masked element masked."""
    _no_axis(axis)
    return mask_rowcols(a, 0)


def mask_cols(a, axis=_NoValue):
    """A 2-d ``a`` with every column that has a masked element masked."""
    _no_axis(axis)
    return mask_rowcols(a, 1)


# Runs of masked elements ------------------------------------------------------------------------------


def flatnotmasked_edges(a):
    """The first and last flat indices of unmasked elements, ``None`` if all are masked."""
    runs = flatnotmasked_contiguous(a)
    return np.array([runs[0].start, runs[-1].stop - 1]) if runs else None


def notmasked_edges(a, axis=None):
    """The indices of the first and last unmasked elements along ``axis``."""
    a = asarray(a)
    if axis is None or a.ndim == 1:
        return flatnotmasked_edges(a)
    return _n._ma_edges(getmaskarray(a), axis)


def flatnotmasked_contiguous(a):
    """The slices of the runs of unmasked elements of the flat ``a``."""
    m = getmask(a)
    return [slice(0, np.size(getdata(a)))] if m is nomask else _n._ma_runs(m, False)


def notmasked_contiguous(a, axis=None):
    """The slices of the runs of unmasked elements along ``axis`` of a 2-d ``a``."""
    a = asarray(a)
    if a.ndim > 2:
        raise NotImplementedError("Currently limited to at most 2D array.")
    if axis is None or a.ndim == 1:
        return flatnotmasked_contiguous(a)
    return _n._ma_lane_runs(getmaskarray(a), axis)


def clump_unmasked(a):
    """The slices of the runs of unmasked elements of a 1-d ``a``."""
    return flatnotmasked_contiguous(a)


def clump_masked(a):
    """The slices of the runs of masked elements of a 1-d ``a``."""
    m = getmask(a)
    return [] if m is nomask else _n._ma_runs(m, True)


# Set operations ---------------------------------------------------------------------------------------


def unique(ar1, return_index=False, return_inverse=False):
    """The sorted unique elements; all masked elements are one masked element, last."""
    values, first, inverse = _n._ma_unique(_pair(asanyarray(ar1)))
    r = (_new(*values), *([first] if return_index else []), *([inverse] if return_inverse else []))
    return r if len(r) > 1 else r[0]


def _sets(name, a, b, assume_unique=False, invert=False):
    return _new(*_n._ma_sets(name, _pair(asanyarray(a)), _pair(asanyarray(b)), assume_unique, invert))


def intersect1d(ar1, ar2, assume_unique=False):
    """The sorted elements in both; masked counts as one value."""
    return _sets("intersect1d", ar1, ar2, assume_unique)


def setxor1d(ar1, ar2, assume_unique=False):
    """The sorted elements in exactly one of the two."""
    return _sets("setxor1d", ar1, ar2, assume_unique)


def in1d(ar1, ar2, assume_unique=False, invert=False):
    """Whether each element of the flat ``ar1`` is in ``ar2``; masked counts as one value."""
    return _sets("in1d", ar1, ar2, assume_unique, invert)


def isin(element, test_elements, assume_unique=False, invert=False):
    """``in1d`` in the shape of ``element``."""
    element = asarray(element)
    return in1d(element, test_elements, assume_unique, invert).reshape(element.shape)


def union1d(ar1, ar2):
    """The sorted elements in either."""
    return _sets("union1d", ar1, ar2)


def setdiff1d(ar1, ar2, assume_unique=False):
    """The sorted unique elements of ``ar1`` not in ``ar2``."""
    return _sets("setdiff1d", ar1, ar2, assume_unique)


def ediff1d(arr, to_end=None, to_begin=None):
    """The differences of consecutive elements of the flat ``arr``."""
    ends = (None if x is None else _pair(asanyarray(x)) for x in (to_end, to_begin))
    return _new(*_n._ma_ediff1d(_pair(asanyarray(arr)), *ends))


# Iteration and application ----------------------------------------------------------------------------


def apply_along_axis(func1d, axis, arr, *args, **kwargs):
    """``func1d`` of each 1-d slice of ``arr`` along ``axis``, the results stacked."""
    arr = asanyarray(arr)
    nd = arr.ndim
    if not -nd <= axis < nd:
        raise np.exceptions.AxisError(f"axis {axis} is out of bounds for array of dimension {nd}")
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
    val = asarray(a)
    for axis in np.atleast_1d(np.asarray(axes)).tolist():
        if axis < 0:
            axis += val.ndim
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

    def __init__(self, a, compressed=True):
        self._arr = asanyarray(a)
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

    def __next__(self):
        if not hasattr(self, "_rest"):
            self._rest = iter(self)
        return next(self._rest)


class mr_class:
    """``mr_``: ``numers.r_`` for masked arrays."""

    def __getitem__(self, key):
        if isinstance(key, str):
            raise MAError("Unavailable for masked array.")
        parts = key if isinstance(key, tuple) else (key,)
        mask = tuple(k if isinstance(k, str) else np.zeros(np.r_[k].shape, dtype=bool) if isinstance(k, slice)
                     else getmaskarray(k) for k in parts)
        data = np.r_[tuple(k if isinstance(k, (str, slice)) else getdata(k) for k in parts)]
        if _b.all(isinstance(k, (str, slice)) or getmask(k) is nomask for k in parts):
            return masked_array(data)
        return masked_array(data, mask=np.r_[mask])

    def __len__(self):
        return 0


mr_ = mr_class()


def unwrap(p, discont=None, axis=-1, *, period=2 * np.pi):
    """``numers.unwrap`` where a masked element is skipped: the next one is compared with the last not masked."""
    p = asanyarray(p)
    mask = getmask(p)
    if mask is nomask:
        result = masked_array(np.unwrap(getdata(p), discont, axis, period=period))
    else:
        axis = range(p.ndim)[axis] if -p.ndim <= axis < p.ndim else np.lib.array_utils.normalize_axis_index(axis, p.ndim)
        # Every masked element takes the last value before it, or else the first after it.
        shape = [1] * p.ndim
        shape[axis] = n = p.shape[axis]
        held = np.maximum.accumulate(np.where(mask, -1, np.arange(n).reshape(shape)), axis=axis)
        if n:
            held = np.where(held < 0, np.argmax(~mask, axis=axis, keepdims=True), held)
        out = np.unwrap(np.take_along_axis(getdata(p), held, axis=axis), discont, axis, period=period)
        out[mask] = 0
        result = masked_array(out, mask=mask.copy())
    result._update_from(p)
    return result.view(type(p))
