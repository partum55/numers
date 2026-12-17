"""A NumPy 2.x replacement in Rust. Use it as ``import numers as np``.

Arrays are ``numers.Array``; nothing here imports NumPy. What is not ported yet raises
``AttributeError``: there is no fallback to NumPy.
"""

import math as _math

from . import _numers, exceptions, linalg
from ._numers import Array, arange, dtype, empty, full, ones, zeros
from ._scalars import (bool, complex64, complex128, complexfloating, float32, float64, floating, generic, inexact,
                       int8, int16, int32, int64, integer, number, signedinteger, uint8, uint16, uint32, uint64,
                       unsignedinteger)

bool_ = bool
byte, ubyte = int8, uint8
short, ushort = int16, uint16
intc, uintc = int32, uint32
long, ulong = (int64, uint64) if dtype("long").itemsize == 8 else (int32, uint32)
longlong, ulonglong = int64, uint64
intp, uintp = int64, uint64
single, double = float32, float64
csingle, cdouble = complex64, complex128

newaxis = None
nan = _math.nan
inf = _math.inf
pi = _math.pi
e = _math.e
euler_gamma = 0.5772156649015329


def asarray(a, dtype=None, order=None, *, copy=None):
    """``a`` as an array: ``a`` itself if it is one already, no copy of buffer-protocol data."""
    return _numers._asarray(a, dtype, copy, order)


asanyarray = asarray


def array(object, dtype=None, *, copy=True, order="K", ndmin=0):
    """A new array of ``object`` (a copy, unless ``copy`` is ``None`` or ``False``)."""
    return _numers._asarray(object, dtype, copy, order, ndmin)


def ascontiguousarray(a, dtype=None):
    """``a`` as a C-contiguous array of at least one dimension."""
    out = _numers._asarray(a, dtype, None, "C")
    return out.reshape(1) if out.ndim == 0 else out


def _reconstruct(shape, typestr, data):
    """Unpickles an ``Array``."""
    return _numers._frombytes(data, typestr, shape)


def __getattr__(name):
    raise AttributeError(f"numers.{name} is not implemented yet")
