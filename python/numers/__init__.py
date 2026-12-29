"""NumPy's API on a Rust core. Use it as ``import numers as np``. Arrays are ``numers.Array``."""

import math as _math
import sys as _sys

from . import _docs, _interop, _missing, _numers, exceptions, fft, linalg, polynomial, random, testing
from ._array_api import __array_api_version__, __array_namespace_info__, _check_device
from ._config import (array2string, array_repr, array_str, errstate, getbufsize, geterr, geterrcall, get_printoptions,
                      printoptions, setbufsize, seterr, seterrcall, set_printoptions, show_config, show_runtime)
from ._methods import (all, amax, amin, any, argmax, argmin, argpartition, argsort, around, choose, clip, compress,
                       copy, cumprod, cumsum, diagonal, matrix_transpose, max, mean, min, minmax, ndim, nonzero, partition,
                       permute_dims, prod, put, ravel, repeat, reshape, round, searchsorted, shape, size, sort, squeeze,
                       std, sum, swapaxes, take, top_k, trace, transpose, var)
from ._shape import (append, array_split, atleast_1d, atleast_2d, atleast_3d, block, broadcast_arrays,
                     broadcast_shapes, broadcast_to, column_stack,
                     concat, concatenate, delete, dsplit, dstack, expand_dims, flip, fliplr, flipud, hsplit, hstack, insert,
                     moveaxis, resize, roll, rollaxis, rot90, split, stack, tile, trim_zeros, unstack, vsplit, vstack, where)
from ._create import (asarray_chkfinite, asfortranarray, astype, bartlett, blackman, diag, diag_indices, diag_indices_from, diagflat, empty_like, eye, fromfunction,
                      fromiter, full_like, geomspace, hamming, hanning, identity, indices, kaiser, linspace, logspace, mask_indices,
                      meshgrid, ones_like, require, tri, tril, tril_indices, tril_indices_from, triu, triu_indices,
                      triu_indices_from, vander, zeros_like)
from ._stats import (average, count_nonzero, cumulative_prod, cumulative_sum, median, nanargmax, nanargmin, nancumprod,
                     nancumsum, nanmax, nanmean, nanmedian, nanmin, nanpercentile, nanprod, nanquantile, nanstd, nansum,
                     nanvar, percentile, ptp, quantile)
from ._numeric import (allclose, angle, array_equal, array_equiv, convolve, corrcoef, correlate, cov, diff, digitize,
                    ediff1d, fix, gradient, histogram, histogram2d, histogram_bin_edges, histogramdd, i0, imag, interp,
                    isclose, iscomplex, iscomplexobj, isneginf, isposinf, isreal, isrealobj, nan_to_num, real,
                    real_if_close, sinc, sort_complex, trapezoid, unwrap)
from ._indexing import (argwhere, bincount, copyto, extract, fill_diagonal, flatnonzero, intersect1d, isin, ix_, lexsort, packbits,
                       pad, place, put_along_axis, putmask, ravel_multi_index, select, setdiff1d, setxor1d,
                       take_along_axis, union1d, unique, unique_all, unique_counts, unique_inverse, unique_values,
                       unpackbits, unravel_index)
from ._misc import (_CopyMode, _NoValue, apply_along_axis, apply_over_axes, base_repr, binary_repr, can_cast, finfo, format_float_positional,
                    format_float_scientific, frompyfunc, iinfo, isdtype, isfortran, isscalar, issubdtype, iterable, ndenumerate,
                    ndindex, promote_types, result_type, vectorize)
from ._types import ScalarType, common_type, mintypecode, sctypeDict, typecodes, typename
from ._tricks import broadcast, c_, index_exp, mgrid, ogrid, piecewise, r_, s_
from ._poly import poly, poly1d, polyadd, polyder, polydiv, polyfit, polyint, polymul, polysub, polyval, roots
from ._products import cross, dot, einsum, einsum_path, inner, kron, outer, tensordot, vdot
from ._io import (frombuffer, fromfile, fromregex, fromstring, genfromtxt, load, loadtxt, save, savetxt, savez,
                  savez_compressed)
from ._numers import (Array, __version__, arange, dtype, empty, from_dlpack, full, may_share_memory, min_scalar_type,
                      ones, shares_memory, ufunc, zeros)
from ._scalars import (bool, bytes_, character, complex64, complex128, complexfloating, datetime64, flexible, float16,
                       float32, float64, float128, floating, generic, inexact, int8, int16, int32, int64, integer, number,
                       signedinteger, str_, timedelta64, uint8, uint16, uint32, uint64, unsignedinteger, void)
from ._datetime import (busday_count, busday_offset, busdaycalendar, datetime_as_string, datetime_data, is_busday)
from ._info import info
from ._interop import register_as_ndarray
from ._numers import flatiter
from ._numers import memmap, nditer, nested_iters
from . import lib, rec
from . import ctypeslib, dtypes, emath, typing
from .rec import recarray, record

ndarray = Array
bool_ = bool
True_, False_ = bool(True), bool(False)
byte, ubyte = int8, uint8
short, ushort = int16, uint16
intc, uintc = int32, uint32
long, ulong = (int64, uint64) if dtype("long").itemsize == 8 else (int32, uint32)
longlong, ulonglong = int64, uint64
intp, uintp = int64, uint64
int_, uint = intp, uintp
half, single, double = float16, float32, float64
csingle, cdouble = complex64, complex128
# numers has no extended precision: its long doubles are doubles. `float128` is binary128.
longdouble = float64
clongdouble = complex256 = complex128

globals().update(_numers._ufuncs())
abs, conj, bitwise_not, mod = absolute, conjugate, invert, remainder
acos, acosh, asin, asinh, atan, atanh, atan2, pow = arccos, arccosh, arcsin, arcsinh, arctan, arctanh, arctan2, power
bitwise_invert, bitwise_left_shift, bitwise_right_shift = invert, left_shift, right_shift
true_divide = divide
_errcall = None

newaxis = None
little_endian = _sys.byteorder == "little"
nan = _math.nan
inf = _math.inf
pi = _math.pi
e = _math.e
euler_gamma = 0.5772156649015329


def asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None):
    """``a`` as an array: ``a`` itself if it is a plain one already, no copy of buffer-protocol data."""
    if like is not None:
        kwargs = {"dtype": dtype, "order": order, "device": device, "copy": copy}
        return _interop._like(asarray, like, (a,), kwargs)
    if device is not None:
        _check_device(device)
    return _numers._asarray(a, dtype, copy, order, subok=False)


def asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None):
    """``a`` as an array: like ``asarray``, but a masked array, a record array or a memmap stays one.

    See https://numpy.org/doc/stable/reference/generated/numpy.asanyarray.html"""
    if like is not None:
        kwargs = {"dtype": dtype, "order": order, "device": device, "copy": copy}
        return _interop._like(asanyarray, like, (a,), kwargs)
    if device is not None:
        _check_device(device)
    if dtype is None and order is None and not copy and isinstance(a, Array):
        return a
    if type(a) is Array:
        return asarray(a, dtype, order, copy=copy)
    return array(a, dtype, copy=copy, order=order, subok=True)


def array(object, dtype=None, *, copy=True, order="K", subok=False, ndmin=0, ndmax=64, like=None):
    """A new array of ``object`` (a copy, unless ``copy`` is ``None`` or ``False``). With ``subok`` a masked
    array or a record array stays one.

    Nested lists deeper than ``ndmax`` raise ``ValueError``."""
    if like is not None:
        kwargs = {"dtype": dtype, "copy": copy, "order": order, "subok": subok, "ndmin": ndmin, "ndmax": ndmax}
        return _interop._like(array, like, (object,), kwargs)
    if subok and type(object) is not Array and isinstance(object, Array):
        return _subclass(object, dtype, copy, order, ndmin, ndmax)
    return _numers._asarray(object, dtype, copy, order, ndmin, ndmax)


def _subclass(a, dtype, copy, order, ndmin, ndmax):
    """``array`` for an array of a Python subclass, which it stays."""
    data = _numers._asarray(a, dtype, copy, order, ndmin, ndmax)
    if data.dtype == a.dtype and data.shape == a.shape and data.strides == a.strides and shares_memory(data, a):
        return a
    if isinstance(a, _numers.memmap):
        return data  # a copy is in memory, not in the file
    through = getattr(type(a), "_numers_array", None)
    return data.view(type(a)) if through is None else through(a, data)


def ascontiguousarray(a, dtype=None, *, like=None):
    """``a`` as a C-contiguous array of at least one dimension."""
    if like is not None:
        return _interop._like(ascontiguousarray, like, (a,), {"dtype": dtype})
    out = _numers._asarray(a, dtype, None, "C", subok=False)
    return out.reshape(1) if out.ndim == 0 else out


def _reconstruct(shape, typestr, data, order="C"):
    """Unpickles an ``Array``."""
    if isinstance(data, list):  # variable-width strings, whose bytes mean nothing apart
        return array(data, dtype=typestr).reshape(shape)
    if isinstance(data, bytes):
        a = _numers._frombytes(data, typestr, shape if order == "C" else shape[::-1])
        return a if order == "C" else a.T
    # A buffer of pickle protocol 5, whose memory the array uses.
    data = data.raw() if hasattr(data, "raw") else data
    return frombuffer(data, typestr).reshape(shape, order=order) if memoryview(data).nbytes else empty(shape, typestr, order)


def __getattr__(name):
    if name == "matlib":  # loaded on first use: importing it warns
        from importlib import import_module
        return import_module(".matlib", __name__)
    raise _missing.missing(__name__, name)


from . import char, ma, strings
from .matrixlib import asmatrix, bmat, matrix

_docs.fill(globals())
matrixlib._keep_matrices(globals())
