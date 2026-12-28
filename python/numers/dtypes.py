"""``numpy.dtypes``: the classes of dtypes. ``isinstance(numers.dtype("f8"), Float64DType)`` holds and
``Float64DType()`` is ``dtype("float64")``; ``type(dtype)`` is always ``numers.dtype``."""

from inspect import Parameter as _Parameter
from inspect import Signature as _Signature

from ._missing import missing as _missing
from ._numers import _string_dtype
from ._numers import dtype as _dtype


class _Meta(type(_dtype)):
    """The class of the dtype classes: a dtype is an instance of the one with its kind and size."""

    def __instancecheck__(cls, d):
        return isinstance(d, _dtype) and d.subdtype is None and cls._holds(d)

    def __call__(cls, *args, **kwargs):
        return cls._make(*args, **kwargs)


def _abstract(name, doc, kinds, base=_dtype):
    def make(*args):
        raise TypeError(f"cannot create 'numpy.dtypes.{name}' instances")

    return _Meta(name, (base,), {"__doc__": doc, "__module__": __name__, "type": None,
                                 "_holds": staticmethod(lambda x: x.kind in kinds), "_make": staticmethod(make)})


NumberAbstractDType = _abstract("NumberAbstractDType", "The dtypes of numbers.", "iufc")
IntegerAbstractDType = _abstract("IntegerAbstractDType", "The dtypes of integers.", "iu", NumberAbstractDType)
SignedIntegerAbstractDType = _abstract("SignedIntegerAbstractDType", "The dtypes of signed integers.", "i",
                                       IntegerAbstractDType)
UnsignedIntegerAbstractDType = _abstract("UnsignedIntegerAbstractDType", "The dtypes of unsigned integers.", "u",
                                         IntegerAbstractDType)
InexactAbstractDType = _abstract("InexactAbstractDType", "The dtypes of floats and complex numbers.", "fc",
                                 NumberAbstractDType)
FloatingAbstractDType = _abstract("FloatingAbstractDType", "The dtypes of floats.", "f", InexactAbstractDType)
ComplexFloatingAbstractDType = _abstract("ComplexFloatingAbstractDType", "The dtypes of complex numbers.", "c",
                                         InexactAbstractDType)
_BASES = {"i": SignedIntegerAbstractDType, "u": UnsignedIntegerAbstractDType, "f": FloatingAbstractDType,
          "c": ComplexFloatingAbstractDType}


def _class(name, doc, d, holds, make):
    # A type with `_dtype` is understood as a dtype: `zeros(2, Float64DType)`.
    return _Meta(name, (_BASES.get(d.kind, _dtype),), {"__doc__": doc, "__module__": __name__, "type": d.type,
                                                       "_dtype": d, "_holds": staticmethod(holds),
                                                       "_make": staticmethod(make)})


def _class_of(d):
    """The class of a dtype, which in NumPy is ``type(d)``."""
    return next((c for n, c in globals().items() if n.endswith("DType") and "Abstract" not in n and isinstance(d, c)),
                type(d))


def _number(name, doc, code):
    d = _dtype(code)

    def make(*args):
        if args:
            raise TypeError("currently only the no-argument instantiation is supported; use `np.dtype` instead.")
        return d

    return _class(name, doc, d, lambda x: x.newbyteorder("=") == d, make)


def _text(name, doc, kind):
    def make(size):
        if size < 0:
            raise ValueError(f"Strings cannot have a negative size but a size of {size} was given")
        return _dtype(f"{kind}{size}")

    return _class(name, doc, _dtype(kind), lambda x: x.kind == kind, make)


def _flexible(name, doc, kind):
    def make(*args):
        raise TypeError(f"{name} can only be instantiated using `np.dtype(...)`")

    return _class(name, doc, _dtype(kind), lambda x: x.kind == kind, make)


BoolDType = _number("BoolDType", "The class of ``dtype('bool')``.", "?")
Int8DType = _number("Int8DType", "The class of ``dtype('int8')``.", "i1")
UInt8DType = _number("UInt8DType", "The class of ``dtype('uint8')``.", "u1")
Int16DType = _number("Int16DType", "The class of ``dtype('int16')``.", "i2")
UInt16DType = _number("UInt16DType", "The class of ``dtype('uint16')``.", "u2")
Int32DType = _number("Int32DType", "The class of ``dtype('int32')``.", "i4")
UInt32DType = _number("UInt32DType", "The class of ``dtype('uint32')``.", "u4")
Int64DType = _number("Int64DType", "The class of ``dtype('int64')``.", "i8")
UInt64DType = _number("UInt64DType", "The class of ``dtype('uint64')``.", "u8")
Float16DType = _number("Float16DType", "The class of ``dtype('float16')``.", "f2")
Float32DType = _number("Float32DType", "The class of ``dtype('float32')``.", "f4")
Float64DType = _number("Float64DType", "The class of ``dtype('float64')``.", "f8")
Complex64DType = _number("Complex64DType", "The class of ``dtype('complex64')``.", "c8")
Complex128DType = _number("Complex128DType", "The class of ``dtype('complex128')``.", "c16")
StrDType = _text("StrDType", "The class of string dtypes; ``StrDType(5)`` is ``dtype('U5')``.", "U")
BytesDType = _text("BytesDType", "The class of byte string dtypes; ``BytesDType(5)`` is ``dtype('S5')``.", "S")
VoidDType = _flexible("VoidDType", "The class of void and structured dtypes.", "V")
DateTime64DType = _flexible("DateTime64DType", "The class of ``datetime64`` dtypes of any unit.", "M")
TimeDelta64DType = _flexible("TimeDelta64DType", "The class of ``timedelta64`` dtypes of any unit.", "m")

StringDType = _class("StringDType", "The class of variable-width string dtypes, ``dtype('T')``; "
                     "``StringDType(na_object=None, coerce=False)``.\n\n"
                     "See https://numpy.org/doc/stable/reference/routines.dtypes.html#numpy.dtypes.StringDType",
                     _dtype("T"), lambda x: x.kind == "T", _string_dtype)
StringDType.__signature__ = _Signature([_Parameter("coerce", _Parameter.KEYWORD_ONLY, default=True),
                                        _Parameter("kwargs", _Parameter.VAR_KEYWORD)])


def _restore_string_dtype(coerce, na):
    """Unpickles a ``StringDType``; ``na`` holds the ``na_object``, if it has one."""
    return _string_dtype(coerce=coerce, **({"na_object": na[0]} if na else {}))


# The C types, which are other names of the same dtypes here.
ByteDType, UByteDType, ShortDType, UShortDType, IntDType, UIntDType = (
    Int8DType, UInt8DType, Int16DType, UInt16DType, Int32DType, UInt32DType)
LongLongDType, ULongLongDType = Int64DType, UInt64DType
LongDType, ULongDType = (Int64DType, UInt64DType) if _dtype("long").itemsize == 8 else (Int32DType, UInt32DType)
LongDoubleDType, CLongDoubleDType = Float64DType, Complex128DType

__all__ = [n for n in dir() if n.endswith("DType")]


def __getattr__(name):
    raise _missing(__name__, name)
