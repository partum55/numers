"""Set routines, searching and indexing helpers."""

from . import _numers as _n
from ._numers import (argwhere, copyto, fill_diagonal, intersect1d, isin, ix_, lexsort, packbits, ravel_multi_index,
                      select, unpackbits, unravel_index)


def unique(ar, return_index=False, return_inverse=False, return_counts=False, axis=None, *, equal_nan=True,
           sorted=True):
    if axis is not None:
        raise NotImplementedError("numers: unique takes no axis=")
    values, index, inverse, counts = _n._unique(ar, return_index, return_inverse, return_counts)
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
    return _Result(("values", "indices", "inverse_indices", "counts"), _n._unique_all(x))


def unique_counts(x):
    values, _, _, counts = _n._unique(x, False, False, True)
    return _Result(("values", "counts"), (values, counts))


def unique_inverse(x):
    from . import asarray
    values, _, inverse, _ = _n._unique(x, False, True, False)
    return _Result(("values", "inverse_indices"), (values, inverse.reshape(asarray(x).shape)))


def unique_values(x):
    return _n._unique(x, False, False, False)[0]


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


def pad(array, pad_width, mode="constant", **kwargs):
    from . import asarray
    a = asarray(array)
    if callable(mode) or set(kwargs) - {"constant_values"}:
        raise NotImplementedError("numers: pad supports constant/edge/reflect/symmetric/wrap and constant_values only")
    pw = _pairs(pad_width, a.ndim)
    cv = kwargs.get("constant_values", 0)
    if not isinstance(cv, (int, float, complex)) and hasattr(cv, "__len__"):
        cvs = _pairs(cv, a.ndim)
        if len({v for p in cvs for v in p}) > 1:
            raise NotImplementedError("numers: pad takes one constant value")
        cv = cvs[0][0]
    return _n._pad(a, pw, mode, cv)


def _pairs(width, ndim):
    from . import asarray
    w = asarray(width)
    if w.ndim == 0:
        w = w.reshape(1, 1)
    elif w.ndim == 1:
        w = w.reshape(1, -1)
    w = w.tolist()
    if len(w) == 1:
        w = w * ndim
    return [(p[0], p[-1]) for p in w]
