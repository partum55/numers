"""Array creation beyond ``zeros``/``ones``/``full``/``arange``."""

from . import _numers as _n
from ._numers import (diag_indices, diag_indices_from, eye, identity, indices, meshgrid, tri, tril_indices,
                      tril_indices_from, triu_indices, triu_indices_from, vander)


def zeros_like(a, dtype=None, order="K", subok=True, shape=None, *, device=None):
    return _n._like("zeros", a, dtype, order, shape)


def ones_like(a, dtype=None, order="K", subok=True, shape=None, *, device=None):
    return _n._like("ones", a, dtype, order, shape)


def empty_like(prototype, dtype=None, order="K", subok=True, shape=None, *, device=None):
    return _n._like("empty", prototype, dtype, order, shape)


def full_like(a, fill_value, dtype=None, order="K", subok=True, shape=None, *, device=None):
    return _n._like("full", a, dtype, order, shape, fill_value)


def linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None, axis=0, *, device=None):
    if axis != 0:
        raise NotImplementedError("numers: linspace takes scalar start/stop only (axis=0)")
    return _n._space("linspace", start, stop, num, endpoint, retstep, dtype)


def logspace(start, stop, num=50, endpoint=True, base=10.0, dtype=None, axis=0):
    return _n._space("logspace", start, stop, num, endpoint, False, dtype, base)


def geomspace(start, stop, num=50, endpoint=True, dtype=None, axis=0):
    return _n._space("geomspace", start, stop, num, endpoint, False, dtype)


def tril(m, k=0):
    return _n._offset("tril", m, k)


def triu(m, k=0):
    return _n._offset("triu", m, k)


def diag(v, k=0):
    return _n._offset("diag", v, k)


def diagflat(v, k=0):
    return _n._offset("diagflat", v, k)


def bartlett(M):
    return _n._window("bartlett", M)


def blackman(M):
    return _n._window("blackman", M)


def hamming(M):
    return _n._window("hamming", M)


def hanning(M):
    return _n._window("hanning", M)


def kaiser(M, beta):
    return _n._window("kaiser", M, beta)


def fromfunction(function, shape, *, dtype=float, **kwargs):
    """``function(*indices)`` over a grid of ``shape``."""
    return function(*indices(shape, dtype=dtype), **kwargs)


def fromiter(iter, dtype, count=-1):
    """A 1-d array of the first ``count`` items of ``iter`` (all if ``count`` is -1)."""
    import itertools
    from . import array
    items = list(iter if count < 0 else itertools.islice(iter, count))
    if 0 <= count != len(items):
        raise ValueError(f"iterator too short: Expected {count} but iterator had only {len(items)} items.")
    return array(items, dtype=dtype)
