"""Tables of the dtypes numers has, and the functions that choose among them."""

import builtins as _b

from . import _numers as _n
from . import _scalars as _s

typecodes = {"Character": "c", "Integer": "bhilqnp", "UnsignedInteger": "BHILQNP", "Float": "efd", "Complex": "FD",
             "AllInteger": "bBhHiIlLqQnNpP", "AllFloat": "efdFD", "Datetime": "Mm", "All": "?bhilqnpBHILQNPefdFDSUVMm"}

_concrete = [_s.bool, _s.complex64, _s.complex128, _s.float16, _s.float32, _s.float64, _s.float128, _s.int8, _s.int16, _s.int32,
             _s.int64, _s.uint8, _s.uint16, _s.uint32, _s.uint64, _s.bytes_, _s.str_, _s.void, _s.datetime64,
             _s.timedelta64]

ScalarType = (int, float, complex, _b.bool, bytes, str, memoryview, *_concrete)

sctypeDict = {name: _n.dtype(name).type for name in (
    "bool", "float16", "float32", "float64", "float128", "complex64", "complex128", "int8", "byte", "uint8", "ubyte", "int16",
    "short", "uint16", "ushort", "int32", "intc", "uint32", "uintc", "int64", "long", "uint64", "ulong", "longlong",
    "ulonglong", "intp", "uintp", "double", "cdouble", "single", "csingle", "half", "bool_", "int_", "uint", "float",
    "complex", "longdouble", "clongdouble", "float128", "complex256", "int", "str", "str_", "bytes", "bytes_", "void", "datetime64", "timedelta64")}


def common_type(*arrays):
    """The float or complex scalar type that holds the values of every array."""
    for a in arrays:
        if isinstance(a, (type, _n.dtype)):
            raise TypeError(f"common_type takes array inputs, not '{a}'. To find a common type for dtypes or scalar types "
                            "use np.result_type or np.promote_types instead.")
    return _n._common_type([a.dtype for a in arrays]).type


def mintypecode(typechars, typeset="GDFgdf", default="d"):
    """The code in ``typeset`` of the smallest type that the given types can be cast to."""
    codes = {t if isinstance(t, str) and t else _n._asarray(t).dtype.char for t in typechars} & set(typeset)
    if not codes:
        return default
    if {"F", "d"} <= codes:
        return "D"
    return _b.min(codes, key="GDFgdfQqLlIiHhBb?".index)


_NAMES = {"S1": "character", "?": "bool", "b": "signed char", "B": "unsigned char", "h": "short", "H": "unsigned short",
          "i": "integer", "I": "unsigned integer", "l": "long integer", "L": "unsigned long integer",
          "q": "long long integer", "Q": "unsigned long long integer", "f": "single precision", "d": "double precision",
          "g": "long precision", "F": "complex single precision", "D": "complex double precision",
          "G": "complex long double precision", "S": "string", "U": "unicode", "V": "void", "O": "object"}


def typename(char):
    """The C name of a type code (deprecated, like NumPy's: use ``dtype(char).name``)."""
    import warnings
    warnings.warn("numpy.typename is deprecated. Use numpy.dtype.name instead.", DeprecationWarning, stacklevel=2)
    return _NAMES[char]
