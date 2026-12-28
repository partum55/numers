"""Array creation beyond ``zeros``/``ones``/``full``/``arange``."""

import warnings as _warnings

from . import _interop
from . import _numers as _n
from ._array_api import _check_device
from ._methods import _masked_aware, diagonal
from ._numers import (diag_indices, diag_indices_from, eye, identity, indices, meshgrid, tri, tril_indices,
                      tril_indices_from, triu_indices, triu_indices_from, vander)


def _like(kind, a, dtype, order, subok, shape, *value):
    out = _n._like(kind, a, dtype, order, shape, *value)
    like = getattr(type(a), "_numers_like", None) if subok else None  # a masked array passes on its mask
    return out if like is None else like(a, out)


def zeros_like(a, dtype=None, order="K", subok=True, shape=None, *, device=None):
    _check_device(device)
    return _like("zeros", a, dtype, order, subok, shape)


def ones_like(a, dtype=None, order="K", subok=True, shape=None, *, device=None):
    _check_device(device)
    return _like("ones", a, dtype, order, subok, shape)


def empty_like(prototype, dtype=None, order="K", subok=True, shape=None, *, device=None):
    _check_device(device)
    return _like("empty", prototype, dtype, order, subok, shape)


def full_like(a, fill_value, dtype=None, order="K", subok=True, shape=None, *, device=None):
    _check_device(device)
    return _like("full", a, dtype, order, subok, shape, fill_value)


def linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None, axis=0, *, device=None):
    _check_device(device)
    return _n._space("linspace", start, stop, num, endpoint, retstep, dtype, axis)


def logspace(start, stop, num=50, endpoint=True, base=10.0, dtype=None, axis=0):
    return _n._space("logspace", start, stop, num, endpoint, False, dtype, axis, base)


def geomspace(start, stop, num=50, endpoint=True, dtype=None, axis=0):
    return _n._space("geomspace", start, stop, num, endpoint, False, dtype, axis)


def tril(m, k=0):
    return _n._offset("tril", m, k)


def triu(m, k=0):
    return _n._offset("triu", m, k)


@_masked_aware
def diag(v, k=0):
    if getattr(v, "ndim", 1) == 2:
        return diagonal(v, k)  # a view, as in NumPy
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


def asfortranarray(a, dtype=None, *, like=None):
    """``a`` as an array in Fortran (column-major) order."""
    if like is not None:
        return _interop._like(asfortranarray, like, (a,), {"dtype": dtype})
    return _n._asarray(a, dtype, None, "F", 1, subok=False)


_REQUIRE = {"C": "C", "C_CONTIGUOUS": "C", "CONTIGUOUS": "C", "F": "F", "F_CONTIGUOUS": "F", "FORTRAN": "F", "A": "A",
            "ALIGNED": "A", "W": "W", "WRITEABLE": "W", "O": "O", "OWNDATA": "O", "E": "E", "ENSUREARRAY": "E"}


def require(a, dtype=None, requirements=None, *, like=None):
    """``a`` as an array with the given flags (``'C'``, ``'F'``, ``'A'``, ``'W'``, ``'O'``), copied if it lacks one."""
    if like is not None:
        return _interop._like(require, like, (a,), {"dtype": dtype, "requirements": requirements})
    from . import asanyarray, asarray
    if isinstance(requirements, str) and requirements.upper() in _REQUIRE:
        requirements = [requirements]
    flags = {_REQUIRE[r.upper()] for r in requirements or ()}
    if isinstance(requirements, str):
        _warnings.warn("Passing several requirements as one string to numpy.require is deprecated. Pass them as a list "
                       f"instead, for example requirements={list(requirements)}.", DeprecationWarning, stacklevel=2)
    need = flags - {"E"}
    if need >= {"C", "F"}:
        raise ValueError('Cannot specify both "C" and "F" order')
    order = "F" if "F" in need else "C" if "C" in need else "A"
    out = (asarray if "E" in flags else asanyarray)(a, dtype, order)  # ``'E'``: no subclass
    return out if all(out.flags[r] for r in need) else out.copy(order)


def astype(x, dtype, /, *, copy=True, device=None):
    """``x`` (an array or a numers scalar) cast to ``dtype``."""
    from . import isscalar
    if not (isinstance(x, _n.Array) or isscalar(x)):
        raise TypeError(f"Input should be a NumPy array or scalar. It is a {type(x)} instead.")
    _check_device(device)
    return x.astype(dtype, copy=copy) if isinstance(x, _n.Array) else _n._asarray(x).astype(dtype)[()]


def asarray_chkfinite(a, dtype=None, order=None):
    """``asarray(a)``, or a ``ValueError`` if it has an infinity or a NaN."""
    from . import asarray, isfinite
    a = asarray(a, dtype, order)
    if not isfinite(a).all():
        raise ValueError("array must not contain infs or NaNs")
    return a


def mask_indices(n, mask_func, k=0):
    """The indices of an ``n`` by ``n`` array that ``mask_func`` (``triu``, ``tril``) keeps."""
    return (mask_func(_n.ones((n, n), int), k) != 0).nonzero()


def fromfunction(function, shape, *, dtype=float, like=None, **kwargs):
    """``function(*indices)`` over a grid of ``shape``."""
    if like is not None:
        return _interop._like(fromfunction, like, (function, shape), {"dtype": dtype, **kwargs})
    return function(*indices(shape, dtype=dtype), **kwargs)


def fromiter(iter, dtype, count=-1, *, like=None):
    """A 1-d array of the first ``count`` items of ``iter`` (all if ``count`` is -1)."""
    if like is not None:
        return _interop._like(fromiter, like, (iter, dtype), {"count": count})
    import itertools
    from . import array, dtype as _dtype
    if type(iter) is list and (count < 0 or count == len(iter)):
        items = iter  # read as it is, as `array` reads it
    else:
        items = list(iter if count < 0 else itertools.islice(iter, count))
    if 0 <= count != len(items):
        raise ValueError(f"iterator too short: Expected {count} but iterator had only {len(items)} items.")
    made = _dtype(dtype)  # after the items: what the iterable raises comes first
    if made.kind in "SUV" and made.itemsize == 0 and made.names is None:
        raise ValueError("Must specify length when using variable-size data-type.")
    if made.shape:  # a subarray dtype: each item is one subarray
        out = _n.empty((len(items), *made.shape), made.base)
        for i, item in enumerate(items):
            out[i] = item
        return out
    return array(items, dtype=dtype)
