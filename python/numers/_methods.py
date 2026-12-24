"""``numers.sum(a, ...)`` and the other functions that are methods of ``Array``."""

import functools as _functools

from . import _numers as _n


def _a(a):
    if type(a) is _n.Array:
        return a
    methods = getattr(type(a), "_numers_methods", None)  # a masked array, whose methods take other arguments
    if methods is not None:
        return methods(a)
    return a if isinstance(a, _n.Array) else _n._asarray(a, None, None, None)


def _masked_aware(f, name=None):
    """``f``, unless its first argument is a masked array, which has its own function of that name."""
    name = name or f.__name__

    @_functools.wraps(f)
    def g(*args, **kwargs):
        a = args[0] if args else next(iter(kwargs.values()), None)
        if type(a) is not _n.Array:
            own = getattr(type(a), "_numers_functions", None)
            if own is not None:
                return own[name](*args, **kwargs)
        return f(*args, **kwargs)
    g.__module__ = "numers"  # where pickle finds it: a builtin's own module does not have the wrapper
    return g


def _kw(**kw):
    return {k: v for k, v in kw.items() if v is not None}


def sum(a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=None):
    return _a(a).sum(axis, dtype, out, keepdims, initial, where)


def prod(a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=None):
    return _a(a).prod(axis, dtype, out, keepdims, initial, where)


def max(a, axis=None, out=None, keepdims=False, initial=None, where=None):
    return _a(a).max(axis, out, keepdims, initial, where)


def min(a, axis=None, out=None, keepdims=False, initial=None, where=None):
    return _a(a).min(axis, out, keepdims, initial, where)


amax, amin = max, min


def mean(a, axis=None, dtype=None, out=None, keepdims=False, *, where=None):
    return _a(a).mean(axis, dtype, out, keepdims, where=where)


def _ddof(ddof, correction):
    if correction is None:
        return ddof
    if ddof != 0:
        raise ValueError("ddof and correction can't be provided simultaneously.")
    return correction


def _about(kind, a, mean, axis, keepdims, ddof, dtype, out, where):
    """``nanvar`` or ``nanstd`` (``kind``) with ``mean=``."""
    if getattr(type(a), "_numers_functions", None) is not None:
        raise NotImplementedError(f"numers: {kind} of a masked array takes no mean=")
    return _n._var_about(kind, a, mean, axis, keepdims, ddof, dtype, out, where)


def var(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=None, mean=None, correction=None):
    ddof = _ddof(ddof, correction)
    given = {} if mean is None else {"mean": mean}  # subclasses such as `matrix` take no `mean=`
    return _a(a).var(axis, dtype, out, ddof, keepdims, where=where, **given)


def std(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=None, mean=None, correction=None):
    ddof = _ddof(ddof, correction)
    given = {} if mean is None else {"mean": mean}  # subclasses such as `matrix` take no `mean=`
    return _a(a).std(axis, dtype, out, ddof, keepdims, where=where, **given)


def any(a, axis=None, out=None, keepdims=False, *, where=None):
    return _a(a).any(axis, out, keepdims, where=where)


def all(a, axis=None, out=None, keepdims=False, *, where=None):
    return _a(a).all(axis, out, keepdims, where=where)


def argmax(a, axis=None, out=None, *, keepdims=False):
    return _a(a).argmax(axis, out, keepdims=keepdims)


def argmin(a, axis=None, out=None, *, keepdims=False):
    return _a(a).argmin(axis, out, keepdims=keepdims)


def cumsum(a, axis=None, dtype=None, out=None):
    return _a(a).cumsum(axis, dtype, out)


def cumprod(a, axis=None, dtype=None, out=None):
    return _a(a).cumprod(axis, dtype, out)


def sort(a, axis=-1, kind=None, order=None, *, stable=None, descending=None):
    a = _a(a).flatten() if axis is None else _a(a).copy()
    a.sort(-1 if axis is None else axis, kind, order, stable=stable, descending=descending)
    return a


def argsort(a, axis=-1, kind=None, order=None, *, stable=None, descending=None):
    return _a(a).argsort(axis, kind, order, stable=stable, descending=descending)


def partition(a, kth, axis=-1, kind="introselect", order=None):
    a = _a(a).flatten() if axis is None else _a(a).copy()
    a.partition(kth, -1 if axis is None else axis, kind, order)
    return a


def argpartition(a, kth, axis=-1, kind="introselect", order=None):
    return _a(a).argpartition(kth, axis, kind, order)


def searchsorted(a, v, side="left", sorter=None):
    return _a(a).searchsorted(v, side, sorter)


def clip(a, a_min=None, a_max=None, out=None, *, min=None, max=None, casting=None):
    return _a(a).clip(a_min if min is None else min, a_max if max is None else max, out, casting=casting)


def round(a, decimals=0, out=None):
    return _a(a).round(decimals, out)


around = round


def _of_plain_matrix(a, name, *args):
    """``a.name(*args)``, but of a matrix the plain array's: NumPy's function gives it 1-D (or a scalar)."""
    if type(a) is _n.Array:  # the common case, without the import
        return getattr(a, name)(*args)
    from . import matrix
    a = _a(a)
    return getattr(_n.Array, name)(a, *args) if isinstance(a, matrix) else getattr(a, name)(*args)


def ravel(a, order="C"):
    return _of_plain_matrix(a, "ravel", order)


def squeeze(a, axis=None):
    return _a(a).squeeze(axis)


def swapaxes(a, axis1, axis2):
    return _a(a).swapaxes(axis1, axis2)


def transpose(a, axes=None):
    return _a(a).transpose(axes)


def permute_dims(a, axes=None):
    return _a(a).transpose(axes)


def matrix_transpose(x):
    return _a(x).mT


def reshape(a, shape=None, order="C", *, newshape=None, copy=None):
    return _a(a).reshape(shape if newshape is None else newshape, order=order, copy=copy)


def diagonal(a, offset=0, axis1=0, axis2=1):
    return _of_plain_matrix(a, "diagonal", offset, axis1, axis2)


def trace(a, offset=0, axis1=0, axis2=1, dtype=None, out=None):
    return _of_plain_matrix(a, "trace", offset, axis1, axis2, dtype, out)


def take(a, indices, axis=None, out=None, mode="raise"):
    return _a(a).take(indices, axis, out, mode)


def put(a, ind, v, mode="raise"):
    if not isinstance(a, _n.Array):
        raise TypeError(f"argument 1 must be numers.Array, not {type(a).__name__}")
    a.put(ind, v, mode)


def repeat(a, repeats, axis=None):
    return _a(a).repeat(repeats, axis)


def choose(a, choices, out=None, mode="raise"):
    return _a(a).choose(choices, out=out, mode=mode)


def compress(condition, a, axis=None, out=None):
    return _a(a).compress(condition, axis, out)


def nonzero(a):
    return _a(a).nonzero()


def ndim(a):
    return _a(a).ndim


def shape(a):
    return _a(a).shape


def size(a, axis=None):
    a = _a(a)
    if axis is None:
        return a.size
    if isinstance(axis, tuple):
        total = 1
        for ax in axis:
            total *= size(a, ax)
        return total
    try:
        return a.shape[axis]
    except IndexError:
        from . import exceptions
        raise exceptions.AxisError(f"axis {axis} is out of bounds for array of dimension {a.ndim}") from None


def copy(a, order="K", subok=False):
    from . import array
    return array(a, order=order, subok=subok)
