"""``numpy.ctypeslib``: arrays as arguments and results of C functions called through ``ctypes``."""

import ctypes as _ctypes
import os as _os

from . import _numers as _n

__all__ = ["as_array", "as_ctypes", "as_ctypes_type", "c_intp", "load_library", "ndpointer"]

c_intp = _ctypes.c_ssize_t
_SCALARS = {_n.dtype(code): c for code, c in (
    ("?", _ctypes.c_bool), ("b", _ctypes.c_byte), ("B", _ctypes.c_ubyte), ("h", _ctypes.c_short),
    ("H", _ctypes.c_ushort), ("i", _ctypes.c_int), ("I", _ctypes.c_uint), ("q", _ctypes.c_longlong),
    ("Q", _ctypes.c_ulonglong), ("l", _ctypes.c_long), ("L", _ctypes.c_ulong), ("f", _ctypes.c_float),
    ("d", _ctypes.c_double))}
_FLAGS = {"C_CONTIGUOUS": 1, "F_CONTIGUOUS": 2, "ALIGNED": 0x100, "WRITEABLE": 0x400, "OWNDATA": 4,
          "WRITEBACKIFCOPY": 0x2000}
_SHORT = {"C": "C_CONTIGUOUS", "CONTIGUOUS": "C_CONTIGUOUS", "F": "F_CONTIGUOUS", "FORTRAN": "F_CONTIGUOUS",
          "A": "ALIGNED", "W": "WRITEABLE", "O": "OWNDATA", "X": "WRITEBACKIFCOPY"}


class _Ctypes:
    """The memory of an array for ``ctypes``; it keeps the array alive.

    See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.ctypes.html"""

    def __init__(self, array):
        self._arr = array

    @property
    def data(self):
        """The address of the first element."""
        return self._arr.__array_interface__["data"][0]

    @property
    def shape(self):
        """The shape as a ``ctypes`` array of ``c_intp``."""
        return self.shape_as(c_intp)

    @property
    def strides(self):
        """The strides in bytes as a ``ctypes`` array of ``c_intp``."""
        return self.strides_as(c_intp)

    def data_as(self, obj):
        """The address as the pointer type ``obj``."""
        p = _ctypes.cast(self.data, obj)
        p._arr = self._arr  # keeps the memory alive
        return p

    def shape_as(self, obj):
        """The shape as a ``ctypes`` array of ``obj``."""
        return (obj * self._arr.ndim)(*self._arr.shape)

    def strides_as(self, obj):
        """The strides in bytes as a ``ctypes`` array of ``obj``."""
        return (obj * self._arr.ndim)(*self._arr.strides)

    @property
    def _as_parameter_(self):
        return _ctypes.c_void_p(self.data)


_n.Array.ctypes = property(_Ctypes, doc=_Ctypes.__doc__)


def load_library(libname, loader_path):
    """The shared library ``libname`` in the directory of ``loader_path``, with the platform's extension added.

    See https://numpy.org/doc/stable/reference/routines.ctypeslib.html"""
    import sys
    import sysconfig
    libname, folder = _os.fsdecode(libname), _os.path.abspath(_os.fsdecode(loader_path))
    names = [libname]
    if not _os.path.splitext(libname)[1]:
        ext = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
        names = [libname + e for e in dict.fromkeys([sysconfig.get_config_var("EXT_SUFFIX") or ext, ext])]
    if not _os.path.isdir(folder):
        folder = _os.path.dirname(folder)
    for name in names:
        path = _os.path.join(folder, name)
        if _os.path.exists(path):
            return _ctypes.cdll[path]
    raise OSError("no file with expected extension")


def _sized(ctype, shape):
    for n in reversed(shape):
        ctype = n * ctype
    return ctype


def as_ctypes_type(dtype):
    """The ``ctypes`` type with the memory layout of ``dtype``.

    See https://numpy.org/doc/stable/reference/routines.ctypeslib.html"""
    d = _n.dtype(dtype)
    if d.subdtype is not None:
        return _sized(as_ctypes_type(d.base), d.shape)
    if d.names is None:
        if d not in _SCALARS:
            raise NotImplementedError(f"Converting {d!r} to a ctypes type")
        return _SCALARS[d]
    fields = sorted(((d.fields[n][1], n, as_ctypes_type(d.fields[n][0])) for n in d.names), key=lambda f: f[0])
    if len(fields) > 1 and all(at == 0 for at, _, _ in fields):
        out = [(name, c) for _, name, c in fields]
        if max(_ctypes.sizeof(c) for _, c in out) != d.itemsize:
            out.append(("", _ctypes.c_char * d.itemsize))
        return type("union", (_ctypes.Union,), {"_fields_": out, "_pack_": 1, "_layout_": "ms", "__module__": None})
    out, end = [], 0
    for at, name, c in [*fields, (d.itemsize, None, None)]:
        if at < end:
            raise NotImplementedError("Overlapping fields")
        if at > end:
            out.append(("", _ctypes.c_char * (at - end)))
        if name is not None:
            out.append((name, c))
            end = at + _ctypes.sizeof(c)
    return type("struct", (_ctypes.Structure,), {"_fields_": out, "_pack_": 1, "_layout_": "ms", "__module__": None})


def as_array(obj, shape=None):
    """An array on the memory of a ``ctypes`` array, or of a pointer to ``shape`` elements.

    See https://numpy.org/doc/stable/reference/routines.ctypeslib.html"""
    if isinstance(obj, _ctypes._Pointer):
        if shape is None:
            raise TypeError("as_array() requires a shape argument when called on a pointer")
        shape = (shape,) if isinstance(shape, int) else shape
        obj = _ctypes.cast(obj, _ctypes.POINTER(_sized(obj._type_, shape))).contents
    return _n._asarray(obj)


def as_ctypes(obj):
    """A ``ctypes`` object on the memory of a C-contiguous, writeable array.

    See https://numpy.org/doc/stable/reference/routines.ctypeslib.html"""
    interface = obj.__array_interface__
    if interface["strides"]:
        raise TypeError("strided arrays not supported")
    address, readonly = interface["data"]
    if readonly:
        raise TypeError("readonly arrays unsupported")
    result = _sized(as_ctypes_type(obj.dtype), interface["shape"]).from_address(address)
    result._numers_owner = obj  # keeps the memory alive
    return result


def _flag_names(flags):
    if isinstance(flags, int):
        return [name for name, bit in _FLAGS.items() if flags & bit]
    if hasattr(flags, "c_contiguous"):
        return [name for name in _FLAGS if flags[name]]
    try:
        flags = [f.strip().upper() for f in (flags.split(",") if isinstance(flags, str) else flags)]
    except Exception as e:
        raise TypeError("invalid flags specification") from e
    return [_SHORT.get(f, f) for f in flags]


class _ndptr(_ctypes.c_void_p):
    """The base of the types ``ndpointer`` makes."""

    @classmethod
    def from_param(cls, obj):
        """The address of an array that fits, for ``argtypes``."""
        if not isinstance(obj, _n.Array):
            raise TypeError("argument must be an ndarray")
        if cls._dtype_ is not None and obj.dtype != cls._dtype_:
            raise TypeError(f"array must have data type {cls._dtype_}")
        if cls._ndim_ is not None and obj.ndim != cls._ndim_:
            raise TypeError(f"array must have {cls._ndim_} dimension(s)")
        if cls._shape_ is not None and obj.shape != cls._shape_:
            raise TypeError(f"array must have shape {cls._shape_}")
        if cls._flags_ is not None and not all(obj.flags[f] for f in cls._flags_):
            raise TypeError(f"array must have flags {cls._flags_}")
        return obj.ctypes


class _concrete_ndptr(_ndptr):
    """An ``ndpointer`` with a dtype and a shape, which can be a ``restype``."""

    def _check_retval_(self):
        return self.contents

    @property
    def contents(self):
        """The array at the address."""
        return as_array(_ctypes.cast(self, _ctypes.POINTER(as_ctypes_type(self._dtype_))), self._shape_)


_pointers = {}


def ndpointer(dtype=None, ndim=None, shape=None, flags=None):
    """A type for ``argtypes`` and ``restype`` that takes only arrays of this dtype, shape and flags.

    See https://numpy.org/doc/stable/reference/routines.ctypeslib.html"""
    dtype = None if dtype is None else _n.dtype(dtype)
    flags = None if flags is None else _flag_names(flags)
    if flags is not None and (bad := [f for f in flags if f not in _FLAGS]):
        raise KeyError(bad[0])
    if shape is not None:
        shape = tuple(shape) if hasattr(shape, "__iter__") else (shape,)
    key = dtype, ndim, shape, None if flags is None else frozenset(flags)
    if key not in _pointers:
        name = "any" if dtype is None else str(id(dtype)) if dtype.names is not None else dtype.str
        name += "" if ndim is None else f"_{ndim}d"
        name += "" if shape is None else "_" + "x".join(map(str, shape))
        name += "" if flags is None else "_" + "_".join(flags)
        base = _ndptr if dtype is None or shape is None else _concrete_ndptr
        _pointers[key] = type(f"ndpointer_{name}", (base,),
                              {"_dtype_": dtype, "_shape_": shape, "_ndim_": ndim, "_flags_": flags})
    return _pointers[key]
