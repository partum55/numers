"""Small utilities: callables over arrays (``vectorize``, ``apply_along_axis``), dtype queries."""

import builtins as _b
import enum
import numbers as _numbers
import warnings as _warnings
from types import GenericAlias as _GenericAlias

from . import _numers as _n
from . import _scalars as _s
from ._numers import (base_repr, binary_repr, can_cast, format_float_positional, format_float_scientific, promote_types,
                      result_type)


def _asarray(a):
    return _n._asarray(a, None, None, None)


def isfortran(a):
    _warnings.warn("numpy.isfortran is deprecated. Use a.flags.fnc instead.", DeprecationWarning, stacklevel=2)
    return _n.isfortran(_asarray(a))


class _CopyMode(enum.Enum):
    """The values of ``copy=``: always, only when needed, never."""

    ALWAYS, NEVER, IF_NEEDED = True, False, 2


# NumPy's marker for an argument that was not given.
_NoValue = type("_NoValueType", (), {"__repr__": lambda self: "<no value>"})()


def isscalar(element):
    return isinstance(element, (_s.generic, _numbers.Number, str, bytes, memoryview))


def iterable(y):
    try:
        iter(y)
    except TypeError:
        return False
    return True


def _kind(kind):
    from . import dtypes
    if isinstance(kind, str):
        names = {"bool": "Bool", "signed integer": "SignedIntegerAbstract", "unsigned integer": "UnsignedIntegerAbstract",
                 "integral": "IntegerAbstract", "real floating": "FloatingAbstract",
                 "complex floating": "ComplexFloatingAbstract", "numeric": "NumberAbstract"}
        if kind not in names:
            raise ValueError(f"kind argument is a string, but {kind!r} is not a known kind name.")
        return getattr(dtypes, names[kind] + "DType")
    if isinstance(kind, type):
        if issubclass(kind, _n.dtype):
            return kind
        d = _n.dtype(kind)
        if d.type is kind:
            return dtypes._class_of(d)
    if isinstance(kind, _n.dtype):
        _warnings.warn("isdtype() with a dtype instance as second argument is deprecated as it has no clear meaning.  Use "
                       "`==` instead which also checks byte-order or use a string/class from `numpy.dtypes.<kind>`. Scalar "
                       "classes (`np.int64`, etc.) can generally be used as well. (Deprecated NumPy 2.6).",
                       DeprecationWarning, stacklevel=3)
        return dtypes._class_of(kind)
    raise TypeError(f"kind argument must be a DType class or string, but it is a {type(kind)}.")


def isdtype(dtype, kind):
    d = dtype
    if isinstance(d, type) and issubclass(d, _s.generic):
        try:
            d = _n.dtype(d)
        except TypeError:
            pass
    if not isinstance(d, _n.dtype):
        raise TypeError("dtype argument must be a NumPy dtype or concrete scalar type, "
                        f"but it is a {type(dtype)}.")
    kinds = [_kind(k) for k in kind] if isinstance(kind, tuple) else [_kind(kind)]
    return _b.any(isinstance(d, k) for k in kinds)


def issubdtype(arg1, arg2):
    a, b = (t if isinstance(t, type) and issubclass(t, _s.generic) else _n.dtype(t).type for t in (arg1, arg2))
    return issubclass(a, b)


def _limits_dtype(x):
    """``(dtype, repr, kind)`` of ``x``, or else of its type. What numers has no dtype for is str, bytes or object."""
    for t in (x.dtype if isinstance(x, _n.Array) else x, type(x)):
        try:
            d = _n.dtype(t)
            return d, repr(d), d.kind
        except TypeError:
            pass
    name, kind = {str: ("<U", "U"), bytes: ("S", "S")}.get(x if isinstance(x, type) else type(x), ("O", "O"))
    return None, f"dtype({name!r})", kind


def _float128_limits():
    """What ``finfo`` says of float128, whose limits no Python float holds."""
    q = _s.float128
    eps, tiny = q(2) ** -112, q(2) ** -16382
    huge = (2 - eps) * q(2) ** 16383
    return {"dtype": _n.dtype("float128"), "_str": "Machine parameters for float128 (IEEE binary128)",
            "eps": eps, "epsneg": eps / 2, "max": huge, "min": -huge,
            "tiny": tiny, "smallest_normal": tiny, "smallest_subnormal": q("6e-4966"), "resolution": q("1e-33"),
            "bits": 128, "precision": 33, "nmant": 112, "machep": -112, "negep": -113, "minexp": -16382,
            "maxexp": 16384, "nexp": 15, "iexp": 15}


class finfo:
    """Limits of a float type, or of the parts of a complex one: ``eps``, ``max``, ``tiny``, ..."""

    _cache = {}  # noqa: RUF012 (shared on purpose)
    __class_getitem__ = classmethod(_GenericAlias)

    def __new__(cls, dtype):
        if dtype is None:
            raise TypeError("dtype must not be None")
        if isinstance(dtype, (type, _n.dtype)) and dtype in cls._cache:
            return cls._cache[dtype]
        d, name, _ = _limits_dtype(dtype)
        info = None if d is None else _n._finfo(d)
        if d is not None and d == _n.dtype("float128"):
            info = _float128_limits()
        if info is None:
            raise ValueError(f"data type {name} not compatible with finfo")
        self = object.__new__(cls)
        self.__dict__.update(info)
        self = cls._cache.setdefault(self.dtype, self)
        if isinstance(dtype, (type, _n.dtype)):
            cls._cache[dtype] = self
        return self

    def __str__(self):
        return self._str

    def __repr__(self):
        digits = {16: 5, 32: 7, 64: 16, 128: 33}[self.bits]
        lo, hi = (format(x, f".{digits}e") for x in (self.min, self.max))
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
    if any(n < 0 for n in shape):
        raise ValueError("negative dimensions are not allowed")
    return itertools.product(*(_b.range(n) for n in shape))


def ndenumerate(arr):
    a = _asarray(arr)
    # `a.flat` reads each element when it is reached, as `a[idx]` does, without the index.
    yield from zip(ndindex(a.shape), a.flat)


def apply_along_axis(func1d, axis, arr, *args, **kwargs):
    """``func1d`` on every 1-d slice of ``arr`` along ``axis``."""
    from . import asanyarray, empty, matrix, moveaxis
    a = moveaxis(_asarray(arr) if isinstance(arr, matrix) else asanyarray(arr), axis, -1)
    outer = a.shape[:-1]
    out = None
    for idx in ndindex(outer):
        r = asanyarray(func1d(a[idx], *args, **kwargs))
        if out is None:
            nd, first = r.ndim, r
            out = empty(outer + r.shape, dtype=r.dtype)
        out[idx] = r
    if out is None:
        raise ValueError("Cannot apply_along_axis when any iteration dimensions are 0")
    if type(first) is not _n.Array and not isinstance(first, matrix):
        out = first.__array_wrap__(out)
    ax = axis % arr.ndim if hasattr(arr, "ndim") else axis % _asarray(arr).ndim
    return moveaxis(out, list(_b.range(len(outer), len(outer) + nd)), list(_b.range(ax, ax + nd))) if nd else out


def apply_over_axes(func, a, axes):
    from . import asanyarray, expand_dims
    val = asanyarray(a)
    for axis in (axes,) if _asarray(axes).ndim == 0 else axes:
        axis = axis + val.ndim if axis < 0 else axis
        res = func(val, axis)
        val = res if res.ndim == val.ndim else expand_dims(res, axis)
        if val.ndim != res.ndim and val.ndim != res.ndim + 1:
            raise ValueError("function is not returning an array of the correct shape")
    return val


def _parse_signature(signature):
    """The core dimension names of the inputs and outputs in a gufunc signature: ``(m,n),(n)->(m)``."""
    import re
    signature = re.sub(r"\s+", "", signature)
    arg = r"\((?:\w+(?:,\w+)*)?\)"
    if not re.match(f"^{arg}(?:,{arg})*->{arg}(?:,{arg})*$", signature):
        raise ValueError(f"not a valid gufunc signature: {signature}")
    return [[tuple(re.findall(r"\w+", a)) for a in re.findall(arg, side)] for side in signature.split("->")]


def _core_shape(sizes, a, dims):
    """Records the sizes of ``a``'s core dimensions in ``sizes``; returns its loop shape."""
    if a.ndim < len(dims):
        raise ValueError(f"{a.ndim}-dimensional argument does not have enough dimensions for all core dimensions "
                         f"{dims!r}")
    loop = a.ndim - len(dims)
    for dim, size in zip(dims, a.shape[loop:]):
        if sizes.setdefault(dim, size) != size:
            raise ValueError(f"inconsistent size for core dimension {dim!r}: {size!r} vs {sizes[dim]!r}")
    return a.shape[:loop]


class vectorize:
    """``pyfunc`` applied elementwise over broadcast arguments (a Python loop, as in NumPy)."""

    def __init__(self, pyfunc=None, otypes=None, doc=None, excluded=None, cache=False, signature=None):
        if pyfunc is not None and not callable(pyfunc):
            raise TypeError("When used as a decorator, only accepts keyword arguments.")
        self.cache, self.signature, self._doc = cache, signature, doc
        self.excluded = set(excluded or ())
        if isinstance(otypes, str):
            for char in otypes:
                if char not in "?bhilqpBHILQPefdgFDGSUVOMm":
                    raise ValueError(f"Invalid otype specified: {char}")
        elif otypes is not None and not iterable(otypes):
            raise ValueError("Invalid otype specification")
        dtypes = [] if otypes is None else [_n.dtype(t) for t in otypes]
        # Of a text dtype only the kind counts: the results decide the length.
        self.otypes = None if otypes is None else [_n.dtype(t.kind) if t.kind in "SU" else t for t in dtypes]
        self._dims = None if signature is None else _parse_signature(signature)
        self.pyfunc = None
        self.__doc__ = doc
        if pyfunc is not None:
            self._bind(pyfunc)

    def _bind(self, pyfunc):
        self.pyfunc = pyfunc
        self.__name__ = getattr(pyfunc, "__name__", type(pyfunc).__name__)
        self.__doc__ = getattr(pyfunc, "__doc__", None) if self._doc is None else self._doc

    def __call__(self, *args, **kwargs):
        if self.pyfunc is None:  # @vectorize(otypes=...) above a def
            self._bind(*args, **kwargs)
            return self
        func = self.pyfunc
        if kwargs or self.excluded:
            names = [k for k in kwargs if k not in self.excluded]
            places = [i for i in _b.range(len(args)) if i not in self.excluded]
            fixed = list(args)

            def func(*values):
                for i, v in zip(places, values):
                    fixed[i] = v
                kwargs.update(zip(names, values[len(places):]))
                return self.pyfunc(*fixed, **kwargs)

            args = [args[i] for i in places] + [kwargs[k] for k in names]
        if self.signature is not None:
            return self._call_core(func, args)
        return self._call_scalars(func, args) if args else func()

    def _call_scalars(self, func, args):
        from . import array, broadcast_arrays
        args, otypes, out = [_asarray(a) for a in args], self.otypes, []
        if otypes is None:
            if any(a.size == 0 for a in args):
                raise ValueError("cannot call `vectorize` on size 0 inputs unless `otypes` is set")
            first = func(*(a.flat[0] for a in args))
            otypes = [_asarray(x).dtype for x in (first if isinstance(first, tuple) else (first,))]
            if self.cache:
                out = [first]
        args = broadcast_arrays(*args)
        shape = args[0].shape
        rows = list(zip(*(a.ravel().tolist() for a in args)))
        out += [func(*row) for row in rows[len(out):]]
        if len(otypes) == 1:
            return array(out, dtype=otypes[0]).reshape(shape)
        return tuple(array([o[k] for o in out], dtype=t).reshape(shape) for k, t in enumerate(otypes))

    def _call_core(self, func, args):
        from . import broadcast_shapes, broadcast_to, zeros
        dims_in, dims_out = self._dims
        if len(args) != len(dims_in):
            raise TypeError(f"wrong number of positional arguments: expected {len(dims_in)!r}, got {len(args)!r}")
        args, sizes, nout = [_asarray(a) for a in args], {}, len(dims_out)
        loop = broadcast_shapes(*[_core_shape(sizes, a, dims) for a, dims in zip(args, dims_in)])

        def shape(dims):
            return loop + tuple(sizes[d] for d in dims)

        args = [broadcast_to(a, shape(dims)) for a, dims in zip(args, dims_in)]
        out = None
        for index in ndindex(loop):
            results = func(*(a[index] for a in args))
            n = len(results) if isinstance(results, tuple) else 1
            if n != nout:
                raise ValueError(f"wrong number of outputs from pyfunc: expected {nout!r}, got {n!r}")
            results = [_asarray(r) for r in (results if nout > 1 else (results,))]
            if out is None:
                for r, dims in zip(results, dims_out):
                    if dims:
                        _core_shape(sizes, r, dims)
                out = [zeros(shape(dims), t) for dims, t in zip(dims_out, self.otypes or [r.dtype for r in results])]
            for o, r in zip(out, results):
                o[index] = r
        if out is None:
            if self.otypes is None:
                raise ValueError("cannot call `vectorize` on size 0 inputs unless `otypes` is set")
            if any(d not in sizes for dims in dims_out for d in dims):
                raise ValueError("cannot call `vectorize` with a signature including new output dimensions on size 0 "
                                 "inputs")
            out = [zeros(shape(dims), t) for dims, t in zip(dims_out, self.otypes)]
        return out[0] if nout == 1 else tuple(out)


class _PyUfunc:
    """What :func:`frompyfunc` makes: a Python function called on each element of broadcast arrays."""

    ntypes, types, signature = 1, property(lambda self: ["O" * self.nin + "->" + "O" * self.nout]), None

    def __init__(self, func, nin, nout, identity):
        if nin + nout > 64:
            raise ValueError("Cannot construct a ufunc with more than 64 operands (requested number were: "
                             f"inputs = {nin} and outputs = {nout})")
        self._func, self.nin, self.nout, self.nargs = func, nin, nout, nin + nout
        self._identity = identity
        self.identity = identity[0] if identity else None
        self.__name__ = f"{getattr(func, '__name__', '?')} (vectorized)"

    def __repr__(self):
        return f"<ufunc '{self.__name__}'>"

    def __call__(self, *args):
        from . import array, broadcast_arrays
        if len(args) != self.nin:
            raise TypeError(f"{self.__name__}() takes from {self.nin} to {self.nargs} positional arguments but "
                            f"{len(args)} were given")
        arrays = broadcast_arrays(*[_asarray(a) for a in args])
        shape = arrays[0].shape if arrays else ()
        out = [self._func(*(a[idx] for a in arrays)) for idx in ndindex(shape)]
        if self.nout == 0:
            return ()
        if self.nout > 1:
            return tuple(array([o[k] for o in out]).reshape(shape) for k in _b.range(self.nout))
        return array(out).reshape(shape)[() if not shape else ...]

    def reduce(self, array, axis=0, *, keepdims=False):
        """The function between all elements along ``axis``, starting from the identity if there is one."""
        if self.nout == 0:
            raise ValueError("reduce not supported for functions returning no value")
        if self.nin != 2 or self.nout != 1:
            raise ValueError("reduce only supported for binary functions returning a single value")
        a = _asarray(array)
        axes = _b.range(a.ndim) if axis is None else axis if isinstance(axis, tuple) else (axis,)
        axes = sorted(i + a.ndim if i < 0 else i for i in axes)
        if len(axes) > 1 and self._identity is None:
            raise ValueError(f"reduction operation '{self.__name__}' is not reorderable, so at most one axis may be "
                             "specified")
        kept = [i for i in _b.range(a.ndim) if i not in axes]
        columns = a.transpose(axes + kept).reshape((-1, *[a.shape[i] for i in kept]))
        if len(columns):
            out = columns[0]
            for row in columns[1:]:
                out = self(out, row)
        elif self.identity is None:
            raise ValueError(f"zero-size array to reduction operation {self.__name__} which has no identity")
        else:
            from . import full
            out = full(columns.shape[1:], self.identity)[()]
        return _asarray(out).reshape([1 if i in axes else n for i, n in enumerate(a.shape)]) if keepdims else out

    def at(self, a, indices, b=None):
        """``a[indices] = func(a[indices], b)`` in place, once for every time an element is selected."""
        if self.nin not in (1, 2):
            raise ValueError("Only unary and binary ufuncs supported at this time")
        if self.nout != 1:
            raise ValueError("Only single output ufuncs supported at this time")
        from . import arange, broadcast_to
        places = arange(a.size).reshape(a.shape)[indices]
        more = [] if self.nin == 1 else [broadcast_to(b, places.shape).ravel()]
        for i, *rest in zip(places.ravel(), *more):
            a.flat[i] = self._func(a.flat[i], *rest)


def frompyfunc(func, /, nin, nout, **kwargs):
    """``func`` as a callable over broadcast arrays (results keep NumPy's dtype discovery, no object dtype)."""
    if kwargs.keys() - {"identity"}:
        raise TypeError(f"frompyfunc() got an unexpected keyword argument {min(kwargs.keys() - {'identity'})!r}")
    return _PyUfunc(func, nin, nout, tuple(kwargs.values()) or None)

