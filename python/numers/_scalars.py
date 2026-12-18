"""NumPy's scalar types, as numers has them: ``numers.float64(1.0)``, ``numers.int8(-3)``.

Each holds one value of its dtype. Arithmetic runs in the Rust core on 0-d arrays, so int8
wraps around and float32 rounds exactly as in NumPy. ``float64`` and ``complex128`` subclass
Python's ``float`` and ``complex``, as in NumPy.
"""

import builtins as _b

from . import _numers as _n

__all__ = ["generic", "number", "integer", "signedinteger", "unsignedinteger", "inexact", "floating",
           "complexfloating", "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
           "uint64", "float16", "float32", "float64", "complex64", "complex128"]


def _binary(name):
    def op(a, b):
        return _n._ufunc(name, a, b)

    def rop(a, b):
        return _n._ufunc(name, b, a)

    return op, rop


class _NumpyDType:
    """Lets NumPy take a scalar type or a scalar as a dtype: ``numpy.zeros(3, dtype=numers.float32)``."""

    def __get__(self, obj, cls):
        return cls.dtype.__numpy_dtype__


class generic:
    """Base of the numers scalar types."""

    __slots__ = ()
    __numpy_dtype__ = _NumpyDType()
    ndim = 0
    shape = ()
    size = 1

    def __new__(cls, value=0):
        if "dtype" not in cls.__dict__:
            raise TypeError(f"cannot create 'numers.{cls.__name__}' instances")
        self = object.__new__(cls)
        self._v = _n._scalar_value(cls.dtype, value)
        return self

    @property
    def itemsize(self):
        return self.dtype.itemsize

    @property
    def nbytes(self):
        return self.dtype.itemsize

    def item(self):
        return self._v

    def __repr__(self):
        if type(self).__name__ == "bool":
            return f"numers.{self._v}_"
        text = str(self)
        if text.startswith("("):
            text = text[1:-1]
        return f"numers.{type(self).__name__}({text})"

    def __str__(self):
        return _n._scalar_str(self)

    def __format__(self, spec):
        return format(self._v, spec)

    def __hash__(self):
        return hash(self._v)

    def __bool__(self):
        return _b.bool(self._v)

    def __int__(self):
        return int(self._v)

    def __float__(self):
        return float(self._v)

    def __complex__(self):
        return complex(self._v)

    def __reduce__(self):
        return type(self), (self._v,)

    def view(self, dtype=None):
        """The same bytes as a scalar of another dtype of this size."""
        return _n._asarray(self).view(dtype)[()]

    __add__, __radd__ = _binary("add")
    __sub__, __rsub__ = _binary("subtract")
    __mul__, __rmul__ = _binary("multiply")
    __truediv__, __rtruediv__ = _binary("divide")
    __floordiv__, __rfloordiv__ = _binary("floor_divide")
    __mod__, __rmod__ = _binary("remainder")
    __pow__, __rpow__ = _binary("power")
    __lshift__, __rlshift__ = _binary("left_shift")
    __rshift__, __rrshift__ = _binary("right_shift")
    __and__, __rand__ = _binary("bitwise_and")
    __or__, __ror__ = _binary("bitwise_or")
    __xor__, __rxor__ = _binary("bitwise_xor")
    __eq__ = _binary("equal")[0]
    __ne__ = _binary("not_equal")[0]
    __lt__ = _binary("less")[0]
    __le__ = _binary("less_equal")[0]
    __gt__ = _binary("greater")[0]
    __ge__ = _binary("greater_equal")[0]

    def __divmod__(self, other):
        return _n._divmod(self, other)

    def __rdivmod__(self, other):
        return _n._divmod(other, self)

    def __neg__(self):
        return _n._ufunc("negative", self)

    def __pos__(self):
        return _n._ufunc("positive", self)

    def __abs__(self):
        return _n._ufunc("absolute", self)

    def __invert__(self):
        return _n._ufunc("invert", self)


class number(generic):
    __slots__ = ()


def _round(self, ndigits=None):
    """``round(x)`` is a Python int; ``round(x, n)`` keeps the type."""
    return round(self._v) if ndigits is None else _n._asarray(self).round(ndigits)


class integer(number):
    __slots__ = ()
    __round__ = _round

    def __index__(self):
        return self._v


class signedinteger(integer):
    __slots__ = ()


class unsignedinteger(integer):
    __slots__ = ()


class inexact(number):
    __slots__ = ()


class floating(inexact):
    __slots__ = ()
    __round__ = _round


class complexfloating(inexact):
    __slots__ = ()


def _concrete(name, base, builtin=None):
    ns = {"__slots__": () if builtin else ("_v",), "dtype": _n.dtype(name), "__module__": "numers"}
    if builtin is not None:
        ns["__new__"] = lambda cls, value=0: builtin.__new__(cls, _n._scalar_value(cls.dtype, value))
        ns["_v"] = property(getattr(builtin, f"__{builtin.__name__}__"))  # the plain float or complex
    return type(name, (base, builtin) if builtin else (base,), ns)


bool = _concrete("bool", generic)
int8 = _concrete("int8", signedinteger)
int16 = _concrete("int16", signedinteger)
int32 = _concrete("int32", signedinteger)
int64 = _concrete("int64", signedinteger)
uint8 = _concrete("uint8", unsignedinteger)
uint16 = _concrete("uint16", unsignedinteger)
uint32 = _concrete("uint32", unsignedinteger)
uint64 = _concrete("uint64", unsignedinteger)
float16 = _concrete("float16", floating)
float32 = _concrete("float32", floating)
float64 = _concrete("float64", floating, float)
complex64 = _concrete("complex64", complexfloating)
complex128 = _concrete("complex128", complexfloating, complex)

for _cls in (generic, number, integer, signedinteger, unsignedinteger, inexact, floating, complexfloating):
    _cls.__module__ = "numers"

_n._register_scalars(generic, {c.__name__: c for c in (bool, int8, int16, int32, int64, uint8, uint16, uint32,
                                                       uint64, float16, float32, float64, complex64,
                                                       complex128)})

# One object each, so that ``x is numers.True_`` works, as in NumPy.
_TRUE, _FALSE = generic.__new__(bool, True), generic.__new__(bool, False)
bool.__new__ = staticmethod(lambda cls, value=False: _TRUE if _n._scalar_value(cls.dtype, value) else _FALSE)
