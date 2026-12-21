"""``numpy.lib.array_utils``: the memory an array spans, and axes as non-negative numbers."""

import operator as _operator

from .._numers import byte_bounds
from ..exceptions import AxisError as _AxisError

__all__ = ["byte_bounds", "normalize_axis_index", "normalize_axis_tuple"]


def normalize_axis_index(axis, ndim, msg_prefix=None):
    """``axis`` of an array of ``ndim`` dimensions, counted from the first one.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.array_utils.normalize_axis_index.html"""
    axis = _operator.index(axis)
    if not -ndim <= axis < ndim:
        raise _AxisError(axis, ndim, msg_prefix)
    return axis + ndim if axis < 0 else axis


def normalize_axis_tuple(axis, ndim, argname=None, allow_duplicate=False):
    """A tuple of axes, or one axis, as a tuple of axes counted from the first one.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.array_utils.normalize_axis_tuple.html"""
    if not isinstance(axis, (tuple, list)):
        try:
            axis = [_operator.index(axis)]
        except TypeError:
            pass
    axis = tuple(normalize_axis_index(ax, ndim, argname) for ax in axis)
    if not allow_duplicate and len(set(axis)) != len(axis):
        raise ValueError(f"repeated axis in `{argname}` argument" if argname else "repeated axis")
    return axis
