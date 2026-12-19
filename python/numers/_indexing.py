"""Set routines, searching and indexing helpers."""

from . import _numers as _n
from ._numers import (argwhere, copyto, fill_diagonal, isin, ix_, lexsort, packbits, ravel_multi_index,
                      select, unpackbits, unravel_index)


def intersect1d(ar1, ar2, assume_unique=False, return_indices=False):
    from . import asarray, concatenate
    a, b = asarray(ar1), asarray(ar2)
    if return_indices or a.dtype.kind not in "US" or b.dtype.kind not in "US":
        return _n.intersect1d(a, b, assume_unique, return_indices)
    # ponytail: strings go through sort and unique; move to the Rust intersect1d with the rest of C6.
    if not assume_unique:
        a, b = unique(a), unique(b)
    aux = concatenate([a.ravel(), b.ravel()])
    aux.sort()
    return aux[:-1][aux[1:] == aux[:-1]]


def unique(ar, return_index=False, return_inverse=False, return_counts=False, axis=None, *, equal_nan=True,
           sorted=True):
    values, index, inverse, counts = _n._unique(ar, return_index, return_inverse, return_counts, equal_nan, axis)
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
    return _Result(("values", "indices", "inverse_indices", "counts"), _n._unique(x, True, True, True, False))


def unique_counts(x):
    values, _, _, counts = _n._unique(x, False, False, True, False)
    return _Result(("values", "counts"), (values, counts))


def unique_inverse(x):
    values, _, inverse, _ = _n._unique(x, False, True, False, False)
    return _Result(("values", "inverse_indices"), (values, inverse))


def unique_values(x):
    return _n._unique(x, False, False, False, False)[0]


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


def putmask(a, mask, values):
    _n.putmask(a, mask, values)


def take_along_axis(arr, indices, axis=-1):
    return _n.take_along_axis(arr, indices, axis)


def put_along_axis(arr, indices, values, axis):
    _n.put_along_axis(arr, indices, values, axis)


_PAD_OPTIONS = {"empty": (), "edge": (), "wrap": (), "constant": ("constant_values",), "linear_ramp": ("end_values",),
                "maximum": ("stat_length",), "mean": ("stat_length",), "median": ("stat_length",),
                "minimum": ("stat_length",), "reflect": ("reflect_type",), "symmetric": ("reflect_type",)}


def pad(array, pad_width, mode="constant", **kwargs):
    """``array`` with ``pad_width`` elements added before and after each axis, made by ``mode``."""
    from . import asarray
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
    length = kwargs.get("stat_length")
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
