"""NumPy's scalar types, as numers has them: ``numers.float64(1.0)``, ``numers.int8(-3)``.

Each holds one value of its dtype. Arithmetic runs in the Rust core on 0-d arrays, so int8
wraps around and float32 rounds exactly as in NumPy. ``float64`` and ``complex128`` subclass
Python's ``float`` and ``complex``, as in NumPy.
"""

import builtins as _b
import decimal as _decimal
import inspect as _inspect
import numbers as _numbers
import operator as _operator
import os as _os
import pickle as _pickle
import types as _types

from . import _numers as _n

__all__ = [
    "bool",
    "bytes_",
    "character",
    "complex64",
    "complex128",
    "complexfloating",
    "datetime64",
    "flexible",
    "float16",
    "float32",
    "float64",
    "float128",
    "floating",
    "generic",
    "inexact",
    "int8",
    "int16",
    "int32",
    "int64",
    "integer",
    "number",
    "signedinteger",
    "str_",
    "timedelta64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "unsignedinteger",
    "void",
]


def _defers(b):
    """Whether ``b`` has a say in the result, so that its own operator runs: ``__array_ufunc__ = None``,
    an array subclass of higher priority (``matrix``), or another object with an ``__array_priority__``
    above a scalar's and no ``__array_ufunc__``."""
    ufunc = getattr(type(b), "__array_ufunc__", False)
    if ufunc is None:
        return True
    if isinstance(b, _n.Array):
        return type(b) is not _n.Array and b.__array_priority__ > _n.Array.__array_priority__
    return ufunc is False and getattr(b, "__array_priority__", generic.__array_priority__) > generic.__array_priority__


_REPEATED = (list, _b.tuple, str, _b.bytes, bytearray)
_QUICK = {name: i for i, name in enumerate(_n._scalar_ops())}


def _binary(name):
    # Numbers go straight to the operation, everything else (and all there is to warn of) to the ufunc.
    quick, i = (_n._scalar_op, _QUICK[name]) if name in _QUICK else (lambda *_: None, 0)
    if name == "multiply":  # an integer repeats a list or a text: Python does it when this declines
        def op(a, b):
            if (r := quick(i, a, b)) is not None:
                return r
            return NotImplemented if isinstance(b, _REPEATED) or _defers(b) else _n._ufunc(name, a, b)

        def rop(a, b):
            if (r := quick(i, b, a)) is not None:
                return r
            return NotImplemented if isinstance(b, _REPEATED) else _n._ufunc(name, b, a)
    else:
        def op(a, b):
            if (r := quick(i, a, b)) is not None:
                return r
            return NotImplemented if _defers(b) else _n._ufunc(name, a, b)

        def rop(a, b):
            if (r := quick(i, b, a)) is not None:
                return r
            try:
                return _n._ufunc(name, b, a)
            except TypeError:
                if type(a).dtype is generic.dtype:  # a class derived from `generic` itself: see `_frozen`
                    return NotImplemented
                raise

    return op, rop


def _unary(name):
    quick, i = _n._scalar_op, _QUICK[name]

    def op(a):
        return _n._ufunc(name, a) if (r := quick(i, a)) is None else r

    return op


def _equality(name):
    quick, i = _n._scalar_op, _QUICK[name]

    def op(a, b):
        if (r := quick(i, a, b)) is not None:
            return r
        if b is None:
            return name == "not_equal"
        if isinstance(b, (str, _b.bytes)) and not isinstance(a, (str, _b.bytes)):
            return bool(name == "not_equal")  # text never equals a number, as in NumPy
        if isinstance(b, _n.Array) and type(b) is not _n.Array:  # which may compare in its own way
            return (_operator.eq if name == "equal" else _operator.ne)(_n._asarray(a), b)
        try:
            return NotImplemented if _defers(b) else _n._ufunc(name, a, b)
        except TypeError:
            if isinstance(b, generic):  # no loop for the two, a number and a date say: never equal
                return bool(name == "not_equal")
            raise

    return op


def _is_sequence(value):
    """Whether a scalar type called with ``value`` makes an array, as NumPy's do."""
    return isinstance(value, (list, _b.tuple, _b.range)) or isinstance(value, _n.Array) and value.ndim > 0


def _scalar(r):
    """A 0-d array as a scalar, as NumPy's scalar methods return it; anything else as it is."""
    return r[()] if isinstance(r, _n.Array) and r.ndim == 0 else r


def _frozen(x):
    """``x`` as a read-only 0-d array."""
    if type(x).dtype is generic.dtype:  # a class derived from `generic` itself, which has no data
        raise TypeError(f"'{type(x).__name__}' object has no dtype")
    a = _n._asarray(x)
    a.setflags(write=False)
    return a


def _delegate(name):
    """The method or attribute ``name`` of a scalar: that of the 0-d array with its value."""
    of_array = getattr(_n.Array, name)
    if not callable(of_array):
        return property(lambda self: _scalar(getattr(_frozen(self), name)), doc=of_array.__doc__)

    def method(self, *args, **kwargs):
        return _scalar(getattr(_n._asarray(self), name)(*args, **kwargs))

    method.__name__, method.__qualname__, method.__doc__ = name, f"generic.{name}", of_array.__doc__
    method.__wrapped__ = of_array  # `inspect.signature` gives the array method's, as in NumPy
    return method


class _NumpyDType:
    """Lets NumPy take a scalar type or a scalar as a dtype: ``numpy.zeros(3, dtype=numers.float32)``."""

    def __get__(self, obj, cls):
        # Classes of flexible length and of times have `dtype` per instance, and `_dtype` for the class.
        dtype = obj.dtype if obj is not None else getattr(cls, "_dtype", getattr(cls, "dtype", None))
        if not isinstance(dtype, _n.dtype):
            raise AttributeError("__numpy_dtype__")  # noqa: TRY004  (an abstract class has no dtype)
        return dtype.__numpy_dtype__

    def __set__(self, obj, value):
        # A data descriptor, so that `pydoc` does not take it for a method of the abstract classes.
        raise AttributeError("__numpy_dtype__ is read-only")


def _array_of(value, dtype):
    """The array of a sequence or an array: an array is cast, the numbers of a sequence have to fit (``np.int8([300])``)."""
    return value.astype(dtype) if isinstance(value, _n.Array) else _n._asarray(value, dtype)


class generic:
    """Base of the numers scalar types."""

    __slots__ = ()
    _numers_own = True  # no class to give results of a ufunc: see `wrapping_type` in Rust
    __numpy_dtype__ = _NumpyDType()
    ndim = 0
    shape = ()
    size = 1

    def __array_wrap__(self, array, context=None, return_scalar=True):
        return array[()] if return_scalar is not False and not array.ndim else array

    def __new__(cls, value=0):
        if not isinstance(getattr(cls, "dtype", None), _n.dtype):  # an abstract class
            raise TypeError(f"cannot create 'numers.{cls.__name__}' instances")
        if _is_sequence(value):
            return _array_of(value, cls.dtype)
        self = object.__new__(cls)
        self._v = _n._scalar_value(cls.dtype, value)
        return self

    @property
    def itemsize(self):
        return self.dtype.itemsize

    @property
    def nbytes(self):
        return self.dtype.itemsize

    def item(self, *args):
        return _n._asarray(self).item(*args) if args else self._v

    __array_priority__ = -1000000.0
    __iter__ = None  # ``__getitem__`` alone would make scalars iterable

    def __getitem__(self, key):
        try:
            return _n._asarray(self)[key]
        except (IndexError, TypeError):
            raise IndexError("invalid index to scalar variable.") from None

    def to_device(self, device, /, *, stream=None):
        """The scalar itself: ``'cpu'`` is the only device (array API).

        See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.to_device.html
        """
        _n._asarray(self).to_device(device, stream=stream)
        return self

    def __copy__(self, /):
        return self  # scalars do not change

    def __deepcopy__(self, memo, /):
        return self

    def __buffer__(self, flags):
        if flags & 1:  # PyBUF_WRITABLE
            raise BufferError("scalar buffer is readonly")
        # Times have no format and are refused, so that NumPy reads them by ``__array_interface__``.
        return memoryview(_frozen(self))

    @property
    def __array_interface__(self):
        a = _frozen(self)
        # A buffer, which keeps the memory alive, where arrays give a bare pointer.
        try:
            data = memoryview(a)
        except BufferError:  # times and raw bytes have no buffer format
            data = a.tobytes()
        return a.__array_interface__ | {"data": data, "strides": ()}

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
    __eq__ = _equality("equal")
    __ne__ = _equality("not_equal")
    __lt__ = _binary("less")[0]
    __le__ = _binary("less_equal")[0]
    __gt__ = _binary("greater")[0]
    __ge__ = _binary("greater_equal")[0]

    def __divmod__(self, other):
        return NotImplemented if _defers(other) else _n._divmod(self, other)

    def __rdivmod__(self, other):
        return _n._divmod(other, self)

    __neg__ = _unary("negative")
    __pos__ = _unary("positive")
    __abs__ = _unary("absolute")

    def __invert__(self):
        return _n._ufunc("invert", self)


def dump(self, /, file, protocol=2):
    """Pickles to ``file``, a path or a binary file object.

    See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.dump.html"""
    if hasattr(file, "write"):
        _pickle.dump(self, file, protocol=protocol)
    else:  # ``fspath``: ``open`` takes a number for a file descriptor
        with open(_os.fspath(file), "wb") as f:
            _pickle.dump(self, f, protocol=protocol)


def dumps(self, /, protocol=2):
    """The pickle of the array, as bytes.

    See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.dumps.html"""
    return _pickle.dumps(self, protocol=protocol)


def _scalar_dump(self, /, file):
    """Pickles to ``file``, a path or a binary file object.

    See https://numpy.org/doc/stable/reference/generated/numpy.generic.dump.html"""
    dump(self, file)


def _scalar_dumps(self, /):
    """The pickle of the scalar, as bytes.

    See https://numpy.org/doc/stable/reference/generated/numpy.generic.dumps.html"""
    return dumps(self)


_scalar_dump.__name__, _scalar_dumps.__name__ = "dump", "dumps"
# NumPy's signatures name no ``protocol``, though its arrays (not its scalars) take one.
dump.__signature__, dumps.__signature__ = _inspect.signature(_scalar_dump), _inspect.signature(_scalar_dumps)
_n.Array.dump, generic.dump = dump, _scalar_dump
_n.Array.dumps, generic.dumps = dumps, _scalar_dumps


def getfield(self, /, dtype, offset=0):
    """The value of ``dtype`` at byte ``offset``.

    See https://numpy.org/doc/stable/reference/generated/numpy.generic.getfield.html"""
    return _scalar(_frozen(self).getfield(dtype, offset))


def setfield(self, val, /, dtype, offset=0):
    """Writes a field of a ``void`` scalar; the other scalars cannot change.

    See https://numpy.org/doc/stable/reference/generated/numpy.generic.setfield.html"""
    if not isinstance(self, void):
        raise TypeError("Can't set fields in a non-void array scalar.")
    self._a.setfield(val, dtype, offset)


generic.getfield, generic.setfield = getfield, setfield


# What NumPy's scalars do not have stays with arrays.
_ARRAY_ONLY = {"argpartition", "dot", "mT", "partition", "to_numpy"}
for _name in dir(_n.Array):
    if not (_name.startswith("_") or _name in _ARRAY_ONLY or _name in vars(generic)):
        setattr(generic, _name, _delegate(_name))
for _name in ("__array__", "__array_namespace__"):
    setattr(generic, _name, _delegate(_name))


for _name in ("item", "to_device", "__copy__", "__deepcopy__"):
    getattr(generic, _name).__wrapped__ = getattr(_n.Array, _name)


def _dlpack(self, *, stream=None, max_version=None, dl_device=None, copy=None):
    """The scalar as a 0-d array for other libraries, in memory of its own."""
    return _n._asarray(self, None, None, None).copy().__dlpack__(stream=stream, max_version=max_version,
                                                                  dl_device=dl_device, copy=copy)


generic.__dlpack__ = _dlpack
generic.__dlpack_device__ = lambda self: (1, 0)


class number(generic):
    """Base of the numeric scalar types."""

    __slots__ = ()

    @classmethod
    def __class_getitem__(cls, item):
        if "dtype" in cls.__dict__:  # NumPy's concrete types have no type variables
            raise TypeError(f"There are no type variables left in numers.{cls.__name__}")
        if isinstance(item, tuple) and len(item) not in ((1, 2) if cls is complexfloating else (1,)):
            raise TypeError(f"Too {'many' if item else 'few'} arguments for numers.{cls.__name__}")
        return _types.GenericAlias(cls, item)


def _round(self, ndigits=None):
    """``round(x)`` is a Python int; ``round(x, n)`` keeps the type."""
    return round(self._v) if ndigits is None else _n._asarray(self).round(ndigits)


class integer(number):
    """Base of the integer scalar types."""

    __slots__ = ()
    __round__ = _round
    numerator = property(lambda self: self)
    denominator = property(lambda self: 1)

    def __index__(self):
        return self._v

    def bit_count(self, /):
        """The number of ones in the binary representation of the absolute value."""
        return self._v.bit_count()

    def is_integer(self, /):
        return True


class signedinteger(integer):
    """Base of the signed integer scalar types."""

    __slots__ = ()


class unsignedinteger(integer):
    """Base of the unsigned integer scalar types."""

    __slots__ = ()


class inexact(number):
    """Base of the floating-point and complex scalar types."""

    __slots__ = ()


class floating(inexact):
    """Base of the floating-point scalar types."""

    __slots__ = ()
    __round__ = _round

    def is_integer(self, /):
        return self._v.is_integer()

    def as_integer_ratio(self, /):
        return self._v.as_integer_ratio()


class float128(floating):
    """IEEE 754 binary128 on every machine: 113 bits of precision, about 34 digits.

    Not NumPy's ``longdouble`` (80 bits on x86), which numers keeps as ``float64``."""

    __slots__ = ("_a",)
    dtype = _n.dtype("float128")

    def __new__(cls, value=0):
        if _is_sequence(value):
            return _array_of(value, cls.dtype)
        a = _n._asarray(value, cls.dtype)  # text keeps every digit
        return a.copy() if a.ndim else cls._of(a.copy())

    @classmethod
    def _of(cls, array):
        self = object.__new__(cls)
        self._a = array
        return self

    def item(self, *args):
        return self._a.item(*args) if args else self

    def __float__(self):
        return float(self._a.astype("float64").item())

    def _parts(self, refuse):
        """The integers m and e with the value m * 2**e; ``refuse`` raises Python's error for inf and nan."""
        bits = int.from_bytes(self._a.tobytes(), "little")
        power, whole = bits >> 112 & 0x7FFF, bits & (1 << 112) - 1
        if power == 0x7FFF:
            refuse(float(self))
        if power:
            whole |= 1 << 112
        return -whole if bits >> 127 else whole, max(power, 1) - 16383 - 112

    def __int__(self):
        whole, power = self._parts(int)
        size = abs(whole) << power if power >= 0 else abs(whole) >> -power
        return -size if whole < 0 else size

    __trunc__ = __int__

    def as_integer_ratio(self, /):
        whole, power = self._parts(_b.float.as_integer_ratio)
        if not whole:
            return 0, 1
        power += (low := (whole & -whole).bit_length() - 1)
        whole >>= low
        return (whole << power, 1) if power >= 0 else (whole, 1 << -power)

    def is_integer(self, /):
        return _b.bool(_n._ufunc("isfinite", self)) and self.as_integer_ratio()[1] == 1

    def __round__(self, ndigits=None):
        if ndigits is not None:
            return self._a.round(ndigits)[()]
        return int(self._a.round()[()])

    @property
    def imag(self):
        return float128()

    def __complex__(self):
        return complex(float(self))

    def __bool__(self):
        return _b.bool(self._a.astype("?").item())

    def __hash__(self):
        x = float(self)
        return hash(x) if x == self else hash(str(self))

    def __repr__(self):
        return f"numers.float128('{self}')"

    def __format__(self, spec):
        return format(_decimal.Decimal(str(self)), spec) if spec else str(self)

    def __reduce__(self):
        return type(self), (str(self),)


class complexfloating(inexact):
    """Base of the complex scalar types."""

    __slots__ = ()

    def __float__(self):
        _n._complex_warning()
        return float(self._v.real)

    def __int__(self):
        _n._complex_warning()
        return int(self._v.real)


def _concrete(name, base, builtin=None):
    ns = {"__slots__": () if builtin else ("_v",), "dtype": _n.dtype(name), "__module__": "numers",
          "__doc__": f"The scalar type of dtype ``{name}``.\n\nSee https://numpy.org/doc/stable/reference/arrays.scalars.html"}
    if builtin is not None:
        ns["__new__"] = lambda cls, value=0: (_array_of(value, cls.dtype) if _is_sequence(value)
                                              else builtin.__new__(cls, _n._scalar_value(cls.dtype, value)))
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
_MISSING = object()


def _of_parts(new):
    """The ``__new__`` of a complex type: of a value or text, or of two parts as ``complex`` takes them."""
    def __new__(cls, real=0, imag=_MISSING):
        if imag is not _MISSING:
            if any(x is None or type(x) is complex for x in (real, imag)):
                raise TypeError(f"Could not convert arguments into a complex scalar. '({real!r}, {imag!r})' given.")
            real = complex(real, imag)
        elif isinstance(real, bytes):
            real = real.decode("ascii")
        return new(cls, real)

    return staticmethod(__new__)


complex64 = _concrete("complex64", complexfloating)
complex64.__new__ = _of_parts(generic.__new__)
complex128 = _concrete("complex128", complexfloating, complex)
complex128.__new__ = _of_parts(complex128.__new__)

class flexible(generic):
    """Base of the scalar types of flexible length (str_, bytes_, void)."""

    __slots__ = ()


class character(flexible):
    """Base of the str_ and bytes_ scalar types."""

    __slots__ = ()


def _joined(kind):
    """``+`` of a text scalar: Python's own, which gives Python's ``kind``, except with an array."""
    def add(self, other):
        return NotImplemented if isinstance(other, _n.Array) else kind.__add__(self, other)

    return add, lambda self, other: NotImplemented


class str_(str, character):
    """A string; its dtype is as wide as it is long."""

    __slots__ = ()
    _dtype = _n.dtype("U")
    _v = property(str.__str__)
    dtype = property(lambda self: _n.dtype(f"U{len(self)}"))

    def __new__(cls, *args, **kwargs):  # `str` has no signature for `inspect`; NumPy's `str_` has one
        return str.__new__(cls, *args, **kwargs)

    __add__, __radd__ = _joined(str)

    def __repr__(self):
        return f"numers.str_({str.__repr__(self)})"

    def __reduce__(self):
        return str_, (self._v,)


class bytes_(bytes, character):
    """A byte string; its dtype is as wide as it is long."""

    __slots__ = ()

    def __new__(cls, *args, **kwargs):
        if len(args) == 1 and isinstance(args[0], str) and not kwargs:
            args = (args[0].encode("ascii"),)
        try:
            return bytes.__new__(cls, *args, **kwargs)
        except (TypeError, ValueError):  # not what `bytes` takes: an array of a sequence, or the text of the value
            if len(args) != 1:
                raise
            if _is_sequence(args[0]):
                return _n._asarray(args[0], cls._dtype, True)
            return bytes.__new__(cls, str(args[0]).encode("ascii"))

    _dtype = _n.dtype("S")
    _v = property(lambda self: bytes(memoryview(self)))
    dtype = property(lambda self: _n.dtype(f"S{len(self)}"))

    __add__, __radd__ = _joined(bytes)

    def __repr__(self):
        return f"numers.bytes_({bytes.__repr__(self)})"

    def __reduce__(self):
        return bytes_, (self._v,)


def _unit(unit):
    """The text between the brackets of ``M8[...]`` for a unit given as ``'s'`` or ``('s', 25)``."""
    if isinstance(unit, bytes):
        unit = unit.decode()
    if unit is None or isinstance(unit, str):
        return unit[1:-1] if unit and unit[0] == "[" and unit[-1] == "]" else unit
    name, count = unit[:2]
    if isinstance(name, bytes):
        name = name.decode()
    return f"{count}{name}"


class _time:
    """What ``datetime64`` and ``timedelta64`` share: a count of units, in a dtype."""

    __slots__ = ()

    @classmethod
    def _of(cls, count, dtype):
        self = object.__new__(cls)
        self._i, self.dtype = count, dtype
        return self

    @property
    def _v(self):
        return self.item()

    def item(self, *args):
        return _n._asarray(self).item(*args)

    def __eq__(self, other):
        same = _n._same_element(self, other)
        if same is None:
            return NotImplemented
        return bool(same)

    def __ne__(self, other):
        same = _n._same_element(self, other)
        return NotImplemented if same is None else bool(not same)

    def __hash__(self):
        return _n._time_hash(self)

    def __bool__(self):
        return self._i != 0

    def __reduce__(self):
        return type(self)._of, (self._i, self.dtype)

    def __format__(self, spec):
        return format(str(self), spec)


class datetime64(_time, generic):
    """A moment, as a number of units from 1970."""

    __slots__ = ("_i", "dtype")
    _dtype = _n.dtype("M8")

    def __new__(cls, value=None, unit=None, /):
        return cls._of(*_n._time_scalar("M", value, _unit(unit)))

    def __repr__(self):
        unit = str(self.dtype)[11:-1] or "generic"
        nat = str(self) == "NaT"
        return f"numers.datetime64('{self}'{f',{unit!r}' if nat or unit[0].isdigit() else ''})"


class timedelta64(_time, signedinteger):
    """A number of units of time."""

    __slots__ = ("_i", "dtype")
    _dtype = _n.dtype("m8")
    __index__ = None

    def __new__(cls, value=0, unit=None, /):
        return cls._of(*_n._time_scalar("m", value, _unit(unit)))

    def __repr__(self):
        unit = str(self.dtype)[12:-1]
        value = "'NaT'" if str(self) == "NaT" else self._i
        return f"numers.timedelta64({value}{f',{unit!r}' if unit else ''})"


class void(flexible):
    """A record, or raw bytes. One taken from an array uses the memory of the array."""

    __slots__ = ("_a",)
    _dtype = _n.dtype("V")
    dtype = property(lambda self: self._a.dtype)

    def __new__(cls, length_or_data, /, dtype=None):
        if dtype is None:
            whole = isinstance(length_or_data, (int, integer)) or (
                isinstance(length_or_data, _n.Array) and not length_or_data.ndim and length_or_data.dtype.kind in "iu")
            if whole:
                size = _operator.index(length_or_data)
                if not 0 <= size < 2**31:
                    raise OverflowError("size must be non-negative and not greater than 2147483647")
                return cls._of(_n.zeros((), f"V{size}"))
        elif (d := _n.dtype(dtype)).kind != "V" or d.shape:
            raise TypeError("void: descr must be a `void` dtype that is not a subarray dtype (structured or "
                            f"unstructured). Got '{d!r}'.")
        a = _n._asarray(length_or_data, "V" if dtype is None else dtype, True)
        return a if a.ndim else cls._of(a)  # an array of a sequence, as in NumPy

    @classmethod
    def _of(cls, array):
        self = object.__new__(cls)
        self._a = array
        return self

    @property
    def _v(self):
        return self._a.item()

    flags = property(lambda self: self._a.flags)  # a record of an array is a view of it, writeable as it is

    def item(self, *args):
        return self._a.item(*args)

    def __repr__(self):
        return f"numers.void({self}{'' if self.dtype.names is None else f', dtype={self.dtype}'})"

    def __len__(self):
        if self.dtype.names is None:
            raise TypeError("object of type 'numers.void' has no len()")
        return len(self.dtype)

    def __iter__(self):
        return iter([self[i] for i in range(len(self))])

    def _name(self, key):
        names = self.dtype.names
        if names is None:
            raise IndexError("invalid index to scalar variable.")
        if isinstance(key, (str, list)):
            return key
        try:
            i = _operator.index(key)
        except TypeError:
            raise IndexError("invalid index") from None
        if not -len(names) <= i < len(names):
            raise IndexError(f"index {i} is out of bounds for size {len(names)}")
        return names[i]

    def __getitem__(self, key):
        if key is Ellipsis or isinstance(key, tuple) and key in ((), (Ellipsis,)):
            return self._a if key else self._a[()]
        v = self._a[self._name(key)]
        if isinstance(key, list):
            return v[()]
        return v[()] if v.ndim == 0 else v

    def __delitem__(self, key):
        if self.dtype.names is None:
            raise IndexError("can't index void scalar without fields")
        raise ValueError("cannot delete scalar field")

    def __setitem__(self, key, value):
        self._a[self._name(key)] = value

    def __eq__(self, other):
        if other is None:
            return False
        same = _n._same_element(self, other)
        if same is None:
            raise TypeError("Cannot compare structured or void to non-void arrays.")
        return bool(same)

    def __ne__(self, other):
        return other is None or bool(not self == other)

    def __hash__(self):
        if self.dtype.names is not None:
            if self._a.flags.writeable:
                raise TypeError("unhashable type: 'writeable void-scalar'")
            return hash(self.item())
        return hash(self._v)

    def __bool__(self):
        return self._a.__bool__()

    def __format__(self, spec):
        return format(str(self), spec)

    def __reduce__(self):
        return type(self)._of, (self._a,)


# The three concrete types NumPy lets take an argument.
bool.__class_getitem__ = datetime64.__class_getitem__ = timedelta64.__class_getitem__ = classmethod(_types.GenericAlias)

for _cls in (flexible, character, str_, bytes_, void, datetime64, timedelta64):
    _cls.__module__ = "numers"

_numbers.Integral.register(integer)
_numbers.Real.register(floating)
_numbers.Complex.register(inexact)
_numbers.Number.register(number)

for _cls in (generic, number, integer, signedinteger, unsignedinteger, inexact, floating, complexfloating):
    _cls.__module__ = "numers"

_n._register_scalars(generic, {c.__name__: c for c in (bool, int8, int16, int32, int64, uint8, uint16, uint32,
                                                       uint64, float16, float32, float64, float128, complex64,
                                                       complex128)}
                     | {"str": str_, "bytes": bytes_, "void": void, "datetime64": datetime64,
                        "timedelta64": timedelta64})

# One object each, so that ``x is numers.True_`` works, as in NumPy.
_TRUE, _FALSE = generic.__new__(bool, True), generic.__new__(bool, False)
bool.__new__ = staticmethod(lambda cls, value=False: _array_of(value, cls.dtype) if _is_sequence(value)
                            else _TRUE if _n._scalar_value(cls.dtype, value) else _FALSE)
