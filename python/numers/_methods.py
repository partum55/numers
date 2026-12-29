"""``numers.sum(a, ...)`` and the other functions that are methods of ``Array``."""

import functools as _functools

from . import _numers as _n
from ._misc import _NoValue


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


def _reduce(a, name, axis, dtype, out, *rest, **given):
    """The method ``name`` of ``a``, which is no plain array: the functions call those themselves, to be fast.

    One that a subclass wrote gets only what the caller gave, as in NumPy."""
    a, args = _a(a), (axis, out) if name in ("max", "min", "any", "all") else (axis, dtype, out)
    kind = type(a)
    if kind is _n.Array or not isinstance(a, _n.Array) or getattr(kind, name) is getattr(_n.Array, name):
        return getattr(a, name)(*args, *rest, **given)
    given |= {"keepdims": rest[-1] or None}
    if len(rest) > 1:
        given["ddof"] = rest[0]
    return getattr(a, name)(axis=axis, **_kw(dtype=dtype), out=out, **_kw(**given))


def sum(a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=None):
    if type(a) is _n.Array:
        return a.sum(axis, dtype, out, keepdims, initial, where)
    return _reduce(a, "sum", axis, dtype, out, keepdims, initial=initial, where=where)


def prod(a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=None):
    if type(a) is _n.Array:
        return a.prod(axis, dtype, out, keepdims, initial, where)
    return _reduce(a, "prod", axis, dtype, out, keepdims, initial=initial, where=where)


def max(a, axis=None, out=None, keepdims=False, initial=None, where=None):
    if type(a) is _n.Array:
        return a.max(axis, out, keepdims, initial, where)
    return _reduce(a, "max", axis, None, out, keepdims, initial=initial, where=where)


def min(a, axis=None, out=None, keepdims=False, initial=None, where=None):
    if type(a) is _n.Array:
        return a.min(axis, out, keepdims, initial, where)
    return _reduce(a, "min", axis, None, out, keepdims, initial=initial, where=where)


amax, amin = max, min


def mean(a, axis=None, dtype=None, out=None, keepdims=False, *, where=None):
    if type(a) is _n.Array:
        return a.mean(axis, dtype, out, keepdims, where=where)
    return _reduce(a, "mean", axis, dtype, out, keepdims, where=where)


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
    if type(a) is _n.Array:
        return a.var(axis, dtype, out, ddof, keepdims, where=where, **given)
    return _reduce(a, "var", axis, dtype, out, ddof, keepdims, where=where, **given)


def std(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=None, mean=None, correction=None):
    ddof = _ddof(ddof, correction)
    given = {} if mean is None else {"mean": mean}  # subclasses such as `matrix` take no `mean=`
    if type(a) is _n.Array:
        return a.std(axis, dtype, out, ddof, keepdims, where=where, **given)
    return _reduce(a, "std", axis, dtype, out, ddof, keepdims, where=where, **given)


def any(a, axis=None, out=None, keepdims=False, *, where=None):
    if type(a) is _n.Array:
        return a.any(axis, out, keepdims, where=where)
    return _reduce(a, "any", axis, None, out, keepdims, where=where)


def all(a, axis=None, out=None, keepdims=False, *, where=None):
    if type(a) is _n.Array:
        return a.all(axis, out, keepdims, where=where)
    return _reduce(a, "all", axis, None, out, keepdims, where=where)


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
    if type(a) is _n.Array:
        a.sort(-1 if axis is None else axis, kind, order, stable=stable, descending=descending)
        return a
    # By name, and `descending` only if it is given: a subclass may have a `sort` of its own.
    more = {} if descending is None else {"descending": descending}
    a.sort(axis=-1 if axis is None else axis, kind=kind, order=order, stable=stable, **more)
    return a


def argsort(a, axis=-1, kind=None, order=None, *, stable=None, descending=None):
    if type(a) is _n.Array:
        return a.argsort(axis, kind, order, stable=stable, descending=descending)
    more = {} if descending is None else {"descending": descending}
    return _a(a).argsort(axis=axis, kind=kind, order=order, stable=stable, **more)


def partition(a, kth, axis=-1, kind=None, order=None, descending=None):
    a = _a(a).flatten() if axis is None else _a(a).copy()
    a.partition(kth, -1 if axis is None else axis, order=order, **_kw(kind=kind, descending=descending))
    return a


def argpartition(a, kth, axis=-1, kind=None, order=None, descending=None):
    return _a(a).argpartition(kth, axis, order=order, **_kw(kind=kind, descending=descending))


def top_k(a, k, /, *, axis=-1, mode="largest", sorted=True):
    if k < 0:
        raise ValueError(f"k(={k}) provided must be a non-negative integer.")
    if mode not in ("largest", "smallest"):
        raise ValueError(f'mode(="{mode}") must be either "largest" or "smallest".')
    from . import asanyarray, take_along_axis
    a, largest = asanyarray(a), mode == "largest"
    if axis is None:
        a, axis = a.ravel(), -1
    axis = _n.normalize_axis_index(axis, a.ndim)
    at = argpartition(a, k - 1 if k else [], axis, descending=largest)[(slice(None),) * axis + (slice(k),)]
    values = take_along_axis(a, at, axis)
    if sorted:
        order = argsort(values, axis, descending=largest)
        values, at = take_along_axis(values, order, axis), take_along_axis(at, order, axis)
    return values, at


def minmax(a, axis=None, out=None, keepdims=False, initial=None, where=None):
    # ponytail: two passes; one for both in Rust if someone needs the speed.
    if out is not None and (type(out) is not tuple or len(out) != 2):
        raise TypeError("'out' must be a tuple of two arrays")
    out_min, out_max = out or (None, None)
    low, high = initial if isinstance(initial, tuple) else (initial, initial)
    smallest = min(a, axis, None, keepdims, low, where)
    largest = max(a, axis, out_max, keepdims, high, where)
    if out_min is None:
        return smallest, largest
    out_min[...] = smallest  # only now: `out_min` may be memory of `a`
    return out_min, largest


def searchsorted(a, v, side="left", sorter=None):
    return _a(a).searchsorted(v, side, sorter)


def clip(a, a_min=_NoValue, a_max=_NoValue, out=None, *, min=_NoValue, max=_NoValue, casting=None):
    if a_min is _NoValue and a_max is _NoValue:
        a_min, a_max = (None if x is _NoValue else x for x in (min, max))
    elif a_min is _NoValue or a_max is _NoValue:
        missing = "a_min" if a_min is _NoValue else "a_max"
        raise TypeError(f"clip() missing 1 required positional argument: '{missing}'")
    elif min is not _NoValue or max is not _NoValue:
        raise ValueError("Passing `min` or `max` keyword argument when `a_min` and `a_max` are provided is forbidden.")
    return _a(a).clip(a_min, a_max, out, casting=casting)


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
    return _a(a).squeeze() if axis is None else _a(a).squeeze(axis)  # a subclass may take no `axis=`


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
    if isinstance(choices, (list, tuple)) and (dtype := _n._weak_dtype(choices)) is not None:
        choices = [_n._asarray(c, dtype) for c in choices]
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
