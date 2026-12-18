"""Small utilities: callables over arrays (``vectorize``, ``apply_along_axis``), dtype queries."""

import builtins as _b
from types import GenericAlias as _GenericAlias

from . import _numers as _n
from . import _scalars as _s
from ._numers import (base_repr, binary_repr, can_cast, format_float_positional, format_float_scientific, promote_types,
                      result_type)


def _asarray(a):
    return _n._asarray(a, None, None, None)


def isfortran(a):
    return _n.isfortran(_asarray(a))


def isscalar(element):
    return isinstance(element, (_s.generic, int, float, complex, str, bytes))


def iterable(y):
    try:
        iter(y)
    except TypeError:
        return False
    return True


_KINDS = {_s.bool: "bool", _s.signedinteger: "signed integer", _s.unsignedinteger: "unsigned integer",
          _s.integer: "integral", _s.floating: "real floating", _s.complexfloating: "complex floating",
          _s.number: "numeric"}


def isdtype(dtype, kind):
    kinds = kind if isinstance(kind, tuple) else (kind,)
    return _n._isdtype(dtype, [_KINDS.get(k, k) for k in kinds])


def issubdtype(arg1, arg2):
    if isinstance(arg1, type) and issubclass(arg1, _s.generic) and "dtype" not in vars(arg1):
        return isinstance(arg2, type) and issubclass(arg1, arg2)
    if isinstance(arg2, type) and issubclass(arg2, _s.generic) and arg2 not in _KINDS and "dtype" not in vars(arg2):
        if arg2 is _s.generic:
            return True
        kinds = ["real floating", "complex floating"]  # inexact
        return _n._isdtype(arg1, kinds)
    return _n._isdtype(arg1, [_KINDS.get(arg2, arg2)])


def _limits_dtype(x):
    """``(dtype, repr, kind)`` of ``x``, or else of its type. What numers has no dtype for is str, bytes or object."""
    for t in (x, type(x)):
        try:
            d = _n.dtype(t)
            return d, repr(d), d.kind
        except TypeError:
            pass
    name, kind = {str: ("<U", "U"), bytes: ("S", "S")}.get(x if isinstance(x, type) else type(x), ("O", "O"))
    return None, f"dtype({name!r})", kind


class finfo:
    """Limits of a float type, or of the parts of a complex one: ``eps``, ``max``, ``tiny``, ..."""

    _cache = {}
    __class_getitem__ = classmethod(_GenericAlias)

    def __new__(cls, dtype):
        if dtype is None:
            raise TypeError("dtype must not be None")
        d, name, _ = _limits_dtype(dtype)
        info = None if d is None else _n._finfo(d)
        if info is None:
            raise ValueError(f"data type {name} not compatible with finfo")
        self = object.__new__(cls)
        self.__dict__.update(info)
        return cls._cache.setdefault(self.dtype, self)

    def __str__(self):
        return self._str

    def __repr__(self):
        digits = {16: 5, 32: 7, 64: 16}[self.bits]
        lo, hi = (format(float(x), f".{digits}e") for x in (self.min, self.max))
        return f"{type(self).__name__}(resolution={self.resolution!s}, min={lo}, max={hi}, dtype={self.dtype})"


class iinfo:
    """Limits of an integer type: ``min``, ``max`` and ``bits``."""

    __class_getitem__ = classmethod(_GenericAlias)

    def __init__(self, int_type):
        self.dtype, _, self.kind = _limits_dtype(int_type)
        info = None if self.dtype is None else _n._iinfo(self.dtype)
        if info is None:
            raise ValueError(f"Invalid integer data type {self.kind!r}.")
        self.bits, self.min, self.max, self._str = info
        self.key = f"{self.kind}{self.bits}"

    def __str__(self):
        return self._str

    def __repr__(self):
        return f"{type(self).__name__}(min={self.min}, max={self.max}, dtype={self.dtype})"


finfo.__module__ = iinfo.__module__ = "numers"


def ndindex(*shape):
    """The indices of an array of ``shape``, in C order."""
    import itertools
    if len(shape) == 1 and isinstance(shape[0], tuple):
        shape = shape[0]
    return itertools.product(*(_b.range(n) for n in shape))


def ndenumerate(arr):
    a = _asarray(arr)
    for idx in ndindex(a.shape):
        yield idx, a[idx]


def apply_along_axis(func1d, axis, arr, *args, **kwargs):
    """``func1d`` on every 1-d slice of ``arr`` along ``axis``."""
    from . import array, moveaxis
    a = moveaxis(_asarray(arr), axis, -1)
    outer = a.shape[:-1]
    results = [_asarray(func1d(a[idx], *args, **kwargs)) for idx in ndindex(outer)]
    if not results:
        raise ValueError("Cannot apply_along_axis when any iteration dimensions are 0")
    out = array([r.tolist() for r in results], dtype=results[0].dtype).reshape(outer + results[0].shape)
    nd = len(results[0].shape)
    ax = axis % arr.ndim if hasattr(arr, "ndim") else axis % _asarray(arr).ndim
    return moveaxis(out, list(_b.range(len(outer), len(outer) + nd)), list(_b.range(ax, ax + nd))) if nd else out


def apply_over_axes(func, a, axes):
    from . import expand_dims
    val = _asarray(a)
    for axis in [axes] if isinstance(axes, int) else axes:
        axis = axis % val.ndim
        res = _asarray(func(val, axis))
        val = res if res.ndim == val.ndim else expand_dims(res, axis)
    return val


class vectorize:
    """``pyfunc`` applied elementwise over broadcast arguments (a Python loop, as in NumPy)."""

    def __init__(self, pyfunc=None, otypes=None, doc=None, excluded=None, cache=False, signature=None):
        if signature is not None:
            raise NotImplementedError("numers: vectorize takes no signature=")
        self.pyfunc, self.otypes, self.excluded = pyfunc, otypes, set(excluded or ())
        self.__doc__ = doc or getattr(pyfunc, "__doc__", None)

    def __call__(self, *args, **kwargs):
        from . import array, broadcast_arrays
        if not args:
            return self.pyfunc(**kwargs)
        arrays = broadcast_arrays(*[_asarray(a) for a in args])
        shape = arrays[0].shape
        out = [self.pyfunc(*(x[idx] for x in arrays), **kwargs) for idx in ndindex(shape)]
        if out and isinstance(out[0], tuple):
            return tuple(array([o[k] for o in out], dtype=self._otype(k)).reshape(shape)
                         for k in _b.range(len(out[0])))
        return array(out, dtype=self._otype(0)).reshape(shape) if shape or not out else array(out[0], dtype=self._otype(0))[()]

    def _otype(self, k):
        if not self.otypes:
            return None
        return self.otypes[k] if not isinstance(self.otypes, str) else self.otypes[k]


def frompyfunc(func, /, nin, nout, *, identity=None):
    """``func`` as a callable over broadcast arrays (results keep NumPy's dtype discovery, no object dtype)."""
    return vectorize(func)
