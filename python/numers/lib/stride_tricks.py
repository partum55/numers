"""``numpy.lib.stride_tricks``: views made from a shape and strides."""

from .._numers import Array, _as_strided, _kept, _sliding_window_view

__all__ = ["as_strided", "sliding_window_view"]


def _tuple(x):
    if x is None:
        return None
    try:
        return tuple(x)
    except TypeError:
        return (x,)


def _of_class(x, view, subok):
    return _kept(x, view) if subok and isinstance(x, Array) else view


def as_strided(x, shape=None, strides=None, subok=False, writeable=True, *, check_bounds=None):
    """A view of the memory of ``x`` with another shape and strides, in bytes.

    Whatever ``check_bounds`` is, a view that would leave that memory raises ``ValueError``.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.as_strided.html"""
    return _of_class(x, _as_strided(x, _tuple(shape), _tuple(strides), writeable), subok)


def sliding_window_view(x, window_shape, axis=None, *, subok=False, writeable=False):
    """Every window of ``window_shape`` elements in ``x``, on new last axes.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.sliding_window_view.html"""
    return _of_class(x, _sliding_window_view(x, _tuple(window_shape), _tuple(axis), writeable), subok)
