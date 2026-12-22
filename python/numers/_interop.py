"""NumPy's override protocols (NEP 13 and NEP 18): NumPy functions called on numers arrays run in numers.

What numers cannot do (no such function, another dtype or keyword) runs in NumPy on converted arguments, so
every call that NumPy can do still works. numers never imports NumPy here: NumPy is the caller.
"""

import abc as _abc
import sys as _sys

from ._config import errstate, geterr
from ._numers import Array
from ._scalars import generic

_OURS = (Array, generic)
# An error numers raises before it writes anything; NumPy then computes the result or raises its own error.
_RETRY = (TypeError, ValueError, NotImplementedError, AttributeError, IndexError, OverflowError)
# These return a dtype, which callers of NumPy compare with NumPy's dtypes.
_DTYPES = {"result_type", "common_type", "min_scalar_type"}


def _ours(func):
    """The numers function with the public name of NumPy's ``func``, or ``None``."""
    module, name = getattr(func, "__module__", None) or "numpy", func.__name__
    if not module.startswith("numpy") or name in _DTYPES:
        return None
    if getattr(_sys.modules.get(module), name, None) is not func:
        return None
    return getattr(_sys.modules.get("numers" + module[5:]), name, None)


def _to_numpy(x, made):
    """``x`` with every numers array in it as a NumPy array on the same memory; ``made`` maps those back."""
    if isinstance(x, Array):
        a = x.__array__()
        made[id(a)] = x, a
        return a
    if isinstance(x, generic) and x.dtype.kind in "SUVMm":
        return x.__array__()[()]
    if isinstance(x, generic):
        return x.dtype.__numpy_dtype__.type(x.item())
    if type(x) in (list, tuple):
        return type(x)([_to_numpy(i, made) for i in x])
    if type(x) is dict:
        return {k: _to_numpy(v, made) for k, v in x.items()}
    return x


def _in_numpy(func, args, kwargs):
    made = {}
    r = func(*_to_numpy(args, made), **_to_numpy(kwargs, made))
    back = lambda a: made[id(a)][0] if id(a) in made else a
    return tuple(map(back, r)) if type(r) is tuple else back(r)


def _in_numers(func, args, kwargs):
    """The call under NumPy's error handling, which ``numpy.errstate`` sets for NumPy's functions."""
    numpy = _sys.modules["numpy"]
    err = numpy.geterr()
    if err == geterr() and "call" not in err.values():
        return func(*args, **kwargs)
    with errstate(call=numpy.geterrcall(), **err):
        return func(*args, **kwargs)


def _array_ufunc(self, ufunc, method, *inputs, **kwargs):
    ndarray = _sys.modules["numpy"].ndarray
    out = kwargs.get("out") or ()
    subclass = False
    for x in (*inputs, *out, kwargs.get("where")):
        if isinstance(x, ndarray):
            subclass |= type(x) is not ndarray
        if not isinstance(x, _OURS) and getattr(type(x), "__array_ufunc__", None) not in (None, ndarray.__array_ufunc__):
            return NotImplemented
    ours = _ours(ufunc)
    # A subclass (``numpy.matrix``) keeps its type and a NumPy ``out`` its memory only in NumPy.
    if ours is not None and not subclass and all(o is None or isinstance(o, Array) for o in out):
        try:
            return _in_numers(getattr(ours, method), inputs, kwargs)
        except _RETRY:
            pass
    return _in_numpy(getattr(ufunc, method), inputs, kwargs)


def _array_function(self, func, types, args, kwargs):
    ndarray = _sys.modules["numpy"].ndarray
    subclass = False
    for t in types:
        if issubclass(t, ndarray):
            subclass |= t is not ndarray
        if not issubclass(t, _OURS) and t.__array_function__ is not ndarray.__array_function__:
            return NotImplemented
    ours = _ours(func)
    if ours is not None and not subclass:
        try:
            return _in_numers(ours, args, kwargs)
        except _RETRY:
            pass
    return _in_numpy(getattr(func, "_implementation", func), args, kwargs)


for _cls in _OURS:
    _cls.__array_ufunc__ = _array_ufunc
    _cls.__array_function__ = _array_function
Array.__array_priority__ = 1.0  # scalars have NumPy's own, the lowest


def _array_wrap(self, array, context=None, return_scalar=False):
    """``array`` as an array of the class of this one."""
    from . import asarray
    out = asarray(array)
    if type(self) is not Array:
        out = out.view(type(self))
    return out[()] if return_scalar and not out.ndim else out


Array.__array_wrap__ = _array_wrap


class _SequencePattern(metaclass=_abc.ABCMeta):
    """``match`` takes arrays apart, as NumPy's do, though they are no ``collections.abc.Sequence``."""

    __abc_tpflags__ = 1 << 5  # Py_TPFLAGS_SEQUENCE, also for the subclasses (memmap, matrix)


_SequencePattern.register(Array)
