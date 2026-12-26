"""Joining, splitting and rearranging arrays."""

import functools as _functools

from . import _numers as _n
from ._methods import _masked_aware
from ._numers import (append, block, broadcast_arrays, broadcast_shapes, broadcast_to, delete, insert, resize,
                      unstack)


def _with_mask(f):
    """``f``, which moves the elements of one array, moving the mask of a masked array too."""
    def of_subclass(a, args, kwargs):
        through = getattr(type(a), "_map", None)
        if through is None:
            return f(a, *args, **kwargs)
        return through(a, lambda x: f(x, *args, **kwargs))

    @_functools.wraps(f)
    def g(*args, **kwargs):
        if args and type(args[0]) is not _n.Array:
            return of_subclass(args[0], args[1:], kwargs)
        return f(*args, **kwargs)
    return g


expand_dims, flip, moveaxis, roll, rollaxis, rot90, tile = map(_with_mask, (
    _n.expand_dims, _n.flip, _n.moveaxis, _n.roll, _n.rollaxis, _n.rot90, _n.tile))
_one_atleast = _with_mask(_n._atleast)


def concatenate(arrays, /, axis=0, out=None, *, dtype=None, casting="same_kind"):
    return _n._join(arrays, "concatenate", axis, out, dtype, casting)


concat = concatenate


def stack(arrays, axis=0, out=None, *, dtype=None, casting="same_kind"):
    return _n._join(arrays, "stack", axis, out, dtype, casting)


def vstack(tup, *, dtype=None, casting="same_kind"):
    return _n._join(tup, "vstack", dtype=dtype, casting=casting)


def hstack(tup, *, dtype=None, casting="same_kind"):
    return _n._join(tup, "hstack", dtype=dtype, casting=casting)


def dstack(tup):
    return _n._join(tup, "dstack")


def column_stack(tup):
    return _n._join(tup, "column_stack")


@_masked_aware
def split(ary, indices_or_sections, axis=0):
    return _n._split(ary, indices_or_sections, axis, False)


@_masked_aware
def array_split(ary, indices_or_sections, axis=0):
    return _n._split(ary, indices_or_sections, axis, True)


def _nd_split(ary, sections, axis, need):
    from . import asanyarray
    a = asanyarray(ary)
    if a.ndim < need:
        raise ValueError(f"{'hvd'[axis if need < 3 else 2]}split only works on arrays of {need} or more dimensions")
    return split(a, sections, axis)


def hsplit(ary, indices_or_sections):
    from . import asanyarray
    a = asanyarray(ary)
    if a.ndim == 0:
        raise ValueError("hsplit only works on arrays of 1 or more dimensions")
    return split(a, indices_or_sections, 1 if a.ndim > 1 else 0)


def vsplit(ary, indices_or_sections):
    return _nd_split(ary, indices_or_sections, 0, 2)


def dsplit(ary, indices_or_sections):
    return _nd_split(ary, indices_or_sections, 2, 3)


def _atleast(arys, n):
    # An array with the dimensions already is given back as it is, so a matrix stays one.
    out = tuple(a if isinstance(a, _n.Array) and a.ndim >= n else _one_atleast(a, n) for a in arys)
    return out[0] if len(out) == 1 else out


def atleast_1d(*arys):
    return _atleast(arys, 1)


def atleast_2d(*arys):
    return _atleast(arys, 2)


def atleast_3d(*arys):
    return _atleast(arys, 3)


def fliplr(m):
    if (m.ndim if type(m) is _n.Array else _n._asarray(m, None, None, None).ndim) < 2:
        raise ValueError("Input must be >= 2-d.")
    return _n.flip(m, 1) if type(m) is _n.Array else flip(m, 1)


def flipud(m):
    if (m.ndim if type(m) is _n.Array else _n._asarray(m, None, None, None).ndim) < 1:
        raise ValueError("Input must be >= 1-d.")
    return _n.flip(m, 0) if type(m) is _n.Array else flip(m, 0)


def trim_zeros(filt, trim="fb", axis=None):
    """``filt`` without its leading and trailing zeros, along ``axis`` or every axis; a 1-d list gives a list."""
    out = _n.trim_zeros(filt, trim, axis)
    if not isinstance(filt, (list, tuple)) or out.ndim != 1:
        return out
    size = len(out)
    if size in (0, len(filt)) or "f" not in trim.lower():
        return filt[:size]
    start = int((_n._asarray(filt, None, None, None) != 0).argmax())
    return filt[start:start + size]


def where(condition, x=None, y=None, /):
    if x is None and y is None:
        return _n._asarray(condition, None, None, None).nonzero()
    if x is None or y is None:
        raise ValueError("either both or neither of x and y should be given")
    return _n._where(condition, x, y)
