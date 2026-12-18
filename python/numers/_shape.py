"""Joining, splitting and rearranging arrays."""

from . import _numers as _n
from ._numers import (append, block, broadcast_arrays, broadcast_shapes, broadcast_to, delete, expand_dims, flip, insert, moveaxis, resize,
                      roll, rollaxis, rot90, tile, trim_zeros, unstack)


def _cast(r, dtype, casting):
    return r if dtype is None else r.astype(dtype, casting=casting)


def concatenate(arrays, axis=0, out=None, *, dtype=None, casting="same_kind"):
    return _cast(_n._join(arrays, "concatenate", axis, out), dtype, casting)


concat = concatenate


def stack(arrays, axis=0, out=None, *, dtype=None, casting="same_kind"):
    return _cast(_n._join(arrays, "stack", axis, out), dtype, casting)


def vstack(tup, *, dtype=None, casting="same_kind"):
    return _cast(_n._join(tup, "vstack"), dtype, casting)


def hstack(tup, *, dtype=None, casting="same_kind"):
    return _cast(_n._join(tup, "hstack"), dtype, casting)


def dstack(tup):
    return _n._join(tup, "dstack")


def column_stack(tup):
    return _n._join(tup, "column_stack")


def split(ary, indices_or_sections, axis=0):
    return _n._split(ary, indices_or_sections, axis, False)


def array_split(ary, indices_or_sections, axis=0):
    return _n._split(ary, indices_or_sections, axis, True)


def _nd_split(ary, sections, axis, need):
    from . import asarray
    a = asarray(ary)
    if a.ndim < need:
        raise ValueError(f"{'hvd'[axis if need < 3 else 2]}split only works on arrays of {need} or more dimensions")
    return split(a, sections, axis)


def hsplit(ary, indices_or_sections):
    from . import asarray
    a = asarray(ary)
    if a.ndim == 0:
        raise ValueError("hsplit only works on arrays of 1 or more dimensions")
    return split(a, indices_or_sections, 1 if a.ndim > 1 else 0)


def vsplit(ary, indices_or_sections):
    return _nd_split(ary, indices_or_sections, 0, 2)


def dsplit(ary, indices_or_sections):
    return _nd_split(ary, indices_or_sections, 2, 3)


def _atleast(arys, n):
    out = tuple(_n._atleast(a, n) for a in arys)
    return out[0] if len(out) == 1 else out


def atleast_1d(*arys):
    return _atleast(arys, 1)


def atleast_2d(*arys):
    return _atleast(arys, 2)


def atleast_3d(*arys):
    return _atleast(arys, 3)


def fliplr(m):
    if _n._asarray(m, None, None, None).ndim < 2:
        raise ValueError("Input must be >= 2-d.")
    return flip(m, 1)


def flipud(m):
    if _n._asarray(m, None, None, None).ndim < 1:
        raise ValueError("Input must be >= 1-d.")
    return flip(m, 0)


def where(condition, x=None, y=None):
    if x is None and y is None:
        return _n._asarray(condition, None, None, None).nonzero()
    if x is None or y is None:
        raise ValueError("either both or neither of x and y should be given")
    return _n._where(condition, x, y)
