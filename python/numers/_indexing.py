"""Set routines, searching and indexing helpers."""

import warnings as _warnings

from . import _numers as _n
from ._methods import _masked_aware
from ._numers import (copyto, fill_diagonal, intersect1d, isin, ix_, lexsort, packbits, ravel_multi_index,
                      select, unpackbits, unravel_index)
from ._shape import _with_mask
from .exceptions import ComplexWarning


argwhere = _masked_aware(_n.argwhere)


@_masked_aware
def unique(ar, return_index=False, return_inverse=False, return_counts=False, axis=None, *, equal_nan=True,
           sorted=True):
    values, index, inverse, counts = _n._unique(ar, return_index, return_inverse, return_counts, equal_nan, axis,
                                                sorted)
    extra = [x for x, want in ((index, return_index), (inverse, return_inverse), (counts, return_counts)) if want]
    return (values, *extra) if extra else values


class _Result(tuple):
    """A tuple whose items are also attributes (NumPy's named-tuple results)."""

    def __new__(cls, names, values):
        self = tuple.__new__(cls, values)
        self._names = names
        return self

    def __getattr__(self, name):
        try:
            return self[self._names.index(name)]
        except ValueError:
            raise AttributeError(name) from None


def unique_all(x):
    return _Result(("values", "indices", "inverse_indices", "counts"), unique(x, True, True, True, equal_nan=False))


def unique_counts(x):
    values, counts = unique(x, return_counts=True, equal_nan=False)
    return _Result(("values", "counts"), (values, counts))


def unique_inverse(x):
    values, inverse = unique(x, return_inverse=True, equal_nan=False)
    return _Result(("values", "inverse_indices"), (values, inverse))


def unique_values(x):
    return unique(x, equal_nan=False)


def union1d(ar1, ar2):
    return _n._setop("union1d", ar1, ar2, False)


def setdiff1d(ar1, ar2, assume_unique=False):
    return _n._setop("setdiff1d", ar1, ar2, assume_unique)


def setxor1d(ar1, ar2, assume_unique=False):
    return _n._setop("setxor1d", ar1, ar2, assume_unique)


def bincount(x, /, weights=None, minlength=0):
    return _n._bincount(x, weights, minlength)


def flatnonzero(a):
    from . import asarray
    return asarray(a).ravel().nonzero()[0]


def extract(condition, arr):
    return _n.extract(condition, arr)


def place(arr, mask, vals):
    _n.place(arr, mask, vals)


def putmask(a, /, mask, values):
    _n.putmask(a, mask, values)


@_with_mask
def take_along_axis(arr, indices, axis=-1):
    return _n.take_along_axis(arr, indices, axis)


def put_along_axis(arr, indices, values, axis):
    _n.put_along_axis(arr, indices, values, axis)


_PAD_OPTIONS = {"empty": (), "edge": (), "wrap": (), "constant": ("constant_values",), "linear_ramp": ("end_values",),
                "maximum": ("stat_length",), "mean": ("stat_length",), "median": ("stat_length",),
                "minimum": ("stat_length",), "reflect": ("reflect_type",), "symmetric": ("reflect_type",)}


def pad(array, pad_width, mode="constant", **kwargs):
    """``array`` with ``pad_width`` elements added before and after each axis, made by ``mode``."""
    from . import asarray, result_type
    a = asarray(array)
    if type(pad_width) is int and pad_width >= 0:
        widths = [(pad_width, pad_width)] * a.ndim
    elif isinstance(pad_width, dict):
        widths = [(0, 0)] * a.ndim
        for axis, width in pad_width.items():
            widths[axis] = (width, width) if isinstance(width, int) else tuple(width)
        pad_width = widths
    if type(pad_width) is not int or pad_width < 0:
        try:
            pad_width = asarray(pad_width)
            integral = pad_width.dtype.kind == "i"
        except TypeError:
            integral = False
        if not integral:
            raise TypeError("`pad_width` must be of integral type.")
        widths = _pairs(pad_width, a.ndim, True)
    if callable(mode):
        return _pad_by(a, widths, mode, kwargs)
    if mode not in _PAD_OPTIONS:
        raise ValueError(f"mode '{mode}' is not supported")
    unsupported = set(kwargs) - set(_PAD_OPTIONS[mode])
    if unsupported:
        raise ValueError(f"unsupported keyword arguments for mode '{mode}': {unsupported}")
    values = kwargs.get("constant_values", kwargs.get("end_values"))
    if "stat_length" in _PAD_OPTIONS[mode] and a.dtype.kind in "USTV":
        raise TypeError(f"mode '{mode}' needs numbers, not dtype {a.dtype}")
    length = kwargs.get("stat_length")
    if mode not in ("constant", "empty") and a.size == 0:
        values = length = None  # nothing to make them from: the axes without elements must stay so
    if mode == "linear_ramp" and values is not None:
        values = asarray(values)
        result_type(1.0, values)  # an error for what is no number
        if values.dtype.kind == "c" and a.dtype.kind != "c":
            _warnings.warn("Casting complex values to real discards the imaginary part", ComplexWarning, stacklevel=2)
            values = values.real
    return _n._pad(a, widths, mode, None if values is None else _pairs(values, a.ndim),
                   None if length is None else _pairs(length, a.ndim, True),
                   kwargs.get("reflect_type") == "odd")


def _pad_by(a, widths, function, kwargs):
    """``a`` in zeros, with ``function(vector, width, axis, kwargs)`` called on every line of every axis."""
    from . import moveaxis, ndindex
    out = _n._pad(a, widths, "constant")
    for axis, width in enumerate(widths):
        lines = moveaxis(out, axis, -1)
        for i in ndindex(lines.shape[:-1]):
            function(lines[i + (Ellipsis,)], width, axis, kwargs)
    return out


def _pairs(x, ndim, index=False):
    """One ``(before, after)`` pair per axis from ``x``: an array, or a list of widths with ``index``."""
    from . import asarray, broadcast_to
    x = asarray(x)
    if x.ndim < 3 and (x.size == 1 or x.size == 2 and x.shape != (2, 1)):
        x = x.ravel()
    if not index:
        return broadcast_to(x, (ndim, 2))
    x = x.round().astype(int)
    if (x < 0).any():
        raise ValueError("index can't contain negative values")
    return [tuple(p) for p in broadcast_to(x, (ndim, 2)).tolist()]
