"""NumPy's override protocols (NEP 13 and NEP 18): NumPy functions called on numers arrays run in numers.

What numers cannot do (no such function, another dtype or keyword) runs in NumPy on converted arguments, so
every call that NumPy can do still works. numers never imports NumPy here: NumPy is the caller (only
``register_as_ndarray``, which the user calls, does).
"""

import abc as _abc
import functools as _functools
import gc as _gc
import inspect as _inspect
import sys as _sys

from ._config import errstate, geterr
from ._numers import Array
from ._numers import ufunc as _ufunc
from ._scalars import generic

_OURS = (Array, generic)
_BUILTIN = {str, bytes, int, float, complex, bool, list, tuple, dict, type(None)}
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


def _like(func, like, args, kwargs):
    """``func(*args, like=like, **kwargs)`` of a numers creation function (NEP 35): ``like`` makes the array."""
    kind = type(like)
    if kind is Array:
        return func(*args, **kwargs)
    override = getattr(kind, "__array_function__", None)
    if override is None or isinstance(like, generic):  # NumPy's scalars have no override
        raise TypeError("The `like` argument must be an array-like that implements the `__array_function__` protocol.")
    if override is _array_function:  # a subclass without its own
        return func(*args, **kwargs)
    numpy = _sys.modules.get("numpy")
    if numpy is not None and override is numpy.ndarray.__array_function__:
        return getattr(numpy, func.__name__)(*args, **kwargs)
    # As NumPy does, pass on what the caller passed: a default is not a keyword that ``like`` has to know.
    params = _inspect.signature(func).parameters
    kwargs = {k: v for k, v in kwargs.items() if k not in params or v is not params[k].default}
    r = override(like, func, (kind,), args, kwargs)
    if r is NotImplemented:
        raise TypeError(f"no implementation found for 'numers.{func.__name__}' on types that implement "
                        f"__array_function__: [{kind!r}]")
    return r


def _overridable(f, protocol):
    """``f`` that hands the call to an argument of another library with ``protocol`` (``__array_ufunc__`` or
    ``__array_function__``), as NumPy's functions do."""
    @_functools.wraps(f)
    def g(*args, **kwargs):
        numpy = _sys.modules.get("numpy")
        for x in args:
            if type(x) in _BUILTIN or isinstance(x, _OURS):
                continue
            override = getattr(type(x), protocol, None)
            if override is None or (numpy is not None and override is getattr(numpy.ndarray, protocol)):
                continue
            if protocol == "__array_ufunc__":
                r = override(x, g, "__call__", *args, **kwargs)
            else:
                r = override(x, g, (type(x),), args, kwargs)
            if r is NotImplemented:
                raise TypeError(f"operand type(s) all returned NotImplemented from {protocol}: {type(x).__name__!r}")
            return r
        return f(*args, **kwargs)
    return g


def register_as_ndarray(on=True):
    """Makes ``isinstance(a, numpy.ndarray)`` true for numers arrays, or with ``on=False`` undoes that; off by default.

    It imports NumPy and makes ``a.__class__`` of every numers array (``numers.ma``, ``matrix`` and other
    subclasses too) be ``numpy.ndarray``, for code that checks with ``isinstance``. NumPy code that then asks
    for ``a.view(numpy.matrix)`` or another of its classes gets one on the same memory. Nothing else changes:
    ``type(a)`` stays the numers class, numers scalars are not affected, and an array does not become an
    ``ndarray`` in memory. C and Cython code that needs a real one refuses it with a ``TypeError`` as before;
    pass ``numpy.asarray(a)`` there, which shares the data. Code that reads ``a.__class__``
    (``functools.singledispatch``) sees ``numpy.ndarray``. The switch is for the whole process.

    See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html"""
    # ``__class__`` cannot be assigned on a type (that changes the type's own class), so the entry goes into
    # the dictionary of ``Array`` itself. Without the switch ``Array`` is untouched and nothing costs more.
    namespace = _gc.get_referents(Array.__dict__)[0]
    if on:
        import numpy
        namespace["__class__"] = property(lambda self: numpy.ndarray)
        # ``numpy.ma`` notes the class of an ``ndarray`` to view its results as, which only NumPy's can be.
        namespace["_baseclass"] = numpy.ndarray
    else:
        namespace.pop("__class__", None)
        namespace.pop("_baseclass", None)
    Array._numers_registered = on  # setting an attribute drops CPython's cache of the lookups on the type


def _array_ufunc(self, ufunc, method, *inputs, **kwargs):
    if not callable(ufunc):
        raise TypeError(f"__array_ufunc__ needs a ufunc, not {type(ufunc).__name__!r}")
    if isinstance(ufunc, _ufunc):  # ``super()`` of a subclass with its own ``__array_ufunc__``
        # As NumPy's, which leaves an operand with an override of its own to that: no recursion.
        for x in (*inputs, *(kwargs.get("out") or ()), kwargs.get("where")):
            if getattr(type(x), "__array_ufunc__", _array_ufunc) is not _array_ufunc:
                return NotImplemented
        return getattr(ufunc, method)(*inputs, **kwargs)
    ndarray = _sys.modules["numpy"].ndarray
    out = kwargs.get("out") or ()
    subclass = False
    for x in (*inputs, *out, kwargs.get("where")):
        if issubclass(type(x), ndarray):  # not ``isinstance``: see ``register_as_ndarray``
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
    if (func.__module__ or "").startswith("numers"):  # ``like=`` of a subclass that calls ``super()``
        return func(*args, **kwargs) if all(issubclass(t, _OURS) for t in types) else NotImplemented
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
Array.__array_priority__ = 0.0  # scalars have NumPy's own, the lowest


def _array_wrap(self, array, context=None, return_scalar=False):
    """``array`` as an array of the class of this one."""
    from . import asarray
    out = asarray(array)
    if type(self) is not Array:
        out = out.view(type(self))
    return out[()] if return_scalar and type(self) is Array and not out.ndim else out


Array.__array_wrap__ = _array_wrap


class _SequencePattern(metaclass=_abc.ABCMeta):
    """``match`` takes arrays apart, as NumPy's do, though they are no ``collections.abc.Sequence``."""

    __abc_tpflags__ = 1 << 5  # Py_TPFLAGS_SEQUENCE, also for the subclasses (memmap, matrix)


_SequencePattern.register(Array)
