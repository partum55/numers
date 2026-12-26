"""``numpy.matrix``: a 2-D ``Array`` whose ``*`` and ``**`` are the matrix product and power.

NumPy deprecates it, so it is all Python over ``Array``, following ``numpy/matrixlib/defmatrix.py``.
"""

import ast
import functools
import sys
import warnings

from . import _numers as _n
from . import linalg
from ._misc import isscalar
from ._products import dot
from ._scalars import generic
from ._shape import concatenate
from ._stats import ptp

__all__ = ["asmatrix", "bmat", "matrix"]

_Array = _n.Array


def _m(a):
    """``a`` as a matrix on the same memory if it is an array (or a tuple or list of them), else ``a``."""
    if type(a) in (tuple, list):
        return type(a)(map(_m, a))
    if not isinstance(a, _Array) or isinstance(a, matrix) and a.ndim == 2:
        return a
    if a.ndim != 2:
        shape = a.shape
        if len(shape) > 2:
            shape = tuple(x for x in shape if x > 1)
            if len(shape) > 2:
                raise ValueError("shape too large to be a matrix.")
        a = _Array.reshape(a, (1,) * (2 - len(shape)) + shape)
    return _Array.view(a, matrix)


def _collapse(r, axis):
    """What a reduction that kept its dimensions gives: a scalar for all axes."""
    return r[0, 0] if axis is None else _m(r)


def _align(r, axis):
    """A 1-D result as a row for ``axis=0``, a column for ``axis=1``."""
    if axis is None:
        return r
    if axis not in (0, 1):
        raise ValueError("unsupported axis")
    return _m(r) if axis == 0 else _m(r).T


def _parse(text):
    """The rows of ``'1 2; 3, 4'``."""
    rows = [[ast.literal_eval(x) for x in row.replace(",", " ").split()]
            for row in text.replace("[", "").replace("]", "").split(";")]
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Rows not the same size.")
    return rows


class matrix(_Array):
    """A 2-D array that stays 2-D, with ``*`` and ``**`` as the matrix product and power.

    See https://numpy.org/doc/stable/reference/generated/numpy.matrix.html"""

    __array_priority__ = 10.0

    def __new__(cls, data, dtype=None, copy=True):
        warnings.warn("the matrix subclass is not the recommended way to represent matrices or deal with linear "
                      "algebra (see https://docs.scipy.org/doc/numpy/user/numpy-for-matlab-users.html). Please adjust "
                      "your code to use regular ndarray.", PendingDeprecationWarning, stacklevel=2)
        dtype = None if dtype is None else _n.dtype(dtype)
        if isinstance(data, matrix):
            if not copy and (dtype is None or dtype == data.dtype):
                return data
            return data.astype(data.dtype if dtype is None else dtype)
        if isinstance(data, _Array):
            out = _m(_Array.view(data))
            if dtype is not None and dtype != data.dtype:
                out = out.astype(dtype)
            elif copy:
                out = out.copy()
        else:
            if isinstance(data, str):
                data = _parse(data)
            out = _n._asarray(data, dtype, True if copy else None, None)
            if out.ndim > 2:
                raise ValueError("matrix must be 2-dimensional")
            out = _m(out)
        return out if cls is matrix else _Array.view(out, cls)

    def __array_finalize__(self, obj):
        # An array seen as a matrix is 2-D at once; what comes of a matrix gets its shape from the methods.
        if self.ndim != 2 and not isinstance(obj, matrix):
            shape = tuple(x for x in self.shape if x > 1) if self.ndim > 2 else self.shape
            if len(shape) > 2:
                raise ValueError("shape too large to be a matrix.")
            self._set_shape((1,) * (2 - len(shape)) + shape)

    def __getitem__(self, index):
        out = _Array.__getitem__(self, index)
        if not isinstance(out, _Array):
            return out
        if out.ndim == 0:
            return out[()]
        if out.ndim == 1:  # a column if the second index picked one, else a row
            column = hasattr(index, "__len__") and len(index) > 1 and isscalar(index[1])
            out = out.reshape((out.size, 1) if column else (1, out.size))
        if isinstance(out, matrix):
            return out
        shape, out = out.shape, _Array.view(out, matrix)
        if out.shape != shape:  # `x[None]` stays 3-D
            out._set_shape(shape)
        return out

    def __setitem__(self, index, value):
        # As NumPy, a view is assigned through ``__getitem__``, so a column takes an (n, 1) value.
        target = self[index]
        if isinstance(target, matrix) and _n.may_share_memory(target, self):
            _Array.__setitem__(target, ..., value)
        else:  # one element, or a selection that is a copy
            _Array.__setitem__(self, index, value)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __reduce__(self):
        return _m, (self.A,)

    def __mul__(self, other):
        if isinstance(other, (_Array, list, tuple)):
            return _m(dot(self, asmatrix(other)))  # a 1-D operand is a row
        if isscalar(other) or not hasattr(other, "__rmul__"):
            return _m(dot(self, other))
        return NotImplemented

    def __rmul__(self, other):
        return _m(dot(other, self))

    def __imul__(self, other):
        self[:] = self * other
        return self

    def __pow__(self, other):
        return _m(linalg.matrix_power(self, other))

    def __ipow__(self, other):
        self[:] = self ** other
        return self

    def __rpow__(self, other):
        # Elementwise for an array on the left, as NumPy; no number to the power of a matrix.
        # A numers scalar is a NumPy scalar here, which gives the elementwise power.
        return _m(_Array.__rpow__(self, other)) if isinstance(other, (_Array, generic)) else NotImplemented

    def view(self, dtype=None, type=None):
        """The same memory, seen as ``dtype``, as a matrix or an array of ``type``."""
        if type is None and isinstance(dtype, builtins_type) and issubclass(dtype, _Array):
            dtype, type = None, dtype
        out = _Array.view(self) if dtype is None else _Array.view(self, dtype)
        if type is None or type is matrix:
            return _m(out)
        return _Array.view(out, type)

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=None):
        """The sum, 2-D along an ``axis``."""
        return _collapse(_Array.sum(self, axis, dtype, out, True, initial, where), axis)

    def prod(self, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=None):
        """The product, 2-D along an ``axis``."""
        return _collapse(_Array.prod(self, axis, dtype, out, True, initial, where), axis)

    def max(self, axis=None, out=None, keepdims=False, initial=None, where=None):
        """The maximum, 2-D along an ``axis``."""
        return _collapse(_Array.max(self, axis, out, True, initial, where), axis)

    def min(self, axis=None, out=None, keepdims=False, initial=None, where=None):
        """The minimum, 2-D along an ``axis``."""
        return _collapse(_Array.min(self, axis, out, True, initial, where), axis)

    def mean(self, axis=None, dtype=None, out=None, keepdims=False, *, where=None):
        """The mean, 2-D along an ``axis``."""
        return _collapse(_Array.mean(self, axis, dtype, out, True, where=where), axis)

    def var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=None):
        """The variance, 2-D along an ``axis``."""
        return _collapse(_Array.var(self, axis, dtype, out, ddof, True, where=where), axis)

    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=None):
        """The standard deviation, 2-D along an ``axis``."""
        return _collapse(_Array.std(self, axis, dtype, out, ddof, True, where=where), axis)

    def any(self, axis=None, out=None, keepdims=False, *, where=None):
        """Whether any element is true, 2-D along an ``axis``."""
        return _collapse(_Array.any(self, axis, out, True, where=where), axis)

    def all(self, axis=None, out=None, keepdims=False, *, where=None):
        """Whether all elements are true, 2-D along an ``axis``."""
        return _collapse(_Array.all(self, axis, out, True, where=where), axis)

    def argmax(self, axis=None, out=None, *, keepdims=False):
        """The index of the maximum, 2-D along an ``axis``."""
        return _align(_Array.argmax(self, axis, out), axis)

    def argmin(self, axis=None, out=None, *, keepdims=False):
        """The index of the minimum, 2-D along an ``axis``."""
        return _align(_Array.argmin(self, axis, out), axis)

    def ptp(self, axis=None, out=None, keepdims=False):
        """The maximum minus the minimum, 2-D along an ``axis``."""
        return _align(ptp(self.A, axis, out), axis)

    @property
    def T(self):
        """The transpose."""
        return _m(_Array.transpose(self))

    @property
    def H(self):
        """The conjugate transpose."""
        return self.T.conj() if self.dtype.kind == "c" else self.T

    @property
    def A(self):
        """The same memory as a plain 2-D ``Array``."""
        return _Array.view(self)

    @property
    def A1(self):
        """The elements as a 1-D ``Array``."""
        return _Array.ravel(self)

    @property
    def I(self):
        """The inverse, or the pseudo-inverse of a matrix that is not square."""
        rows, columns = self.shape
        return asmatrix((linalg.inv if rows == columns else linalg.pinv)(self))

    getT, getH, getA, getA1, getI = T.fget, H.fget, A.fget, A1.fget, I.fget

    @property
    def mT(self):
        """The transpose."""
        return self.T

    @property
    def real(self):
        """The real part, a view."""
        return _m(_Array.real.__get__(self))

    @real.setter
    def real(self, value):
        _Array.real.__set__(self, value)

    @property
    def imag(self):
        """The imaginary part."""
        return _m(_Array.imag.__get__(self))

    @imag.setter
    def imag(self, value):
        _Array.imag.__set__(self, value)

    def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
        out = _Array.astype(self, dtype, order, casting, subok, copy)
        return _m(out) if subok else out

    astype.__doc__ = _Array.astype.__doc__

    __numers_wrap__ = staticmethod(_m)  # for the results of ufuncs
    _numers_own = True  # makes its results itself: see `derived_class` in Rust


builtins_type = type  # ``view`` has a parameter named ``type``


def _as_matrix(name, made=_m):
    """``Array``'s method ``name``, its arrays made matrices."""
    of_array = getattr(_Array, name)

    def method(self, *args, **kwargs):
        return made(of_array(self, *args, **kwargs))

    method.__name__, method.__qualname__, method.__doc__ = name, f"matrix.{name}", of_array.__doc__
    return method


for _name in ("add", "radd", "sub", "rsub", "truediv", "rtruediv", "floordiv", "rfloordiv", "mod", "rmod", "divmod",
              "rdivmod", "lshift", "rlshift", "rshift", "rrshift", "and", "rand", "or", "ror", "xor", "rxor", "eq",
              "ne", "lt", "le", "gt", "ge", "neg", "pos", "abs", "invert", "matmul", "rmatmul"):
    setattr(matrix, f"__{_name}__", _as_matrix(f"__{_name}__"))
for _name in ("__copy__", "__deepcopy__", "argpartition", "argsort", "byteswap", "choose", "clip", "compress",
              "conj", "conjugate", "copy", "cumprod", "cumsum", "diagonal", "dot", "flatten", "ravel", "repeat",
              "reshape", "round", "squeeze", "swapaxes", "transpose"):
    setattr(matrix, _name, _as_matrix(_name))
for _name in ("take", "trace"):  # NumPy makes even their scalars 1 x 1 matrices
    setattr(matrix, _name, _as_matrix(_name, lambda r: _m(_n._asarray(r, None, None, None))))


def asmatrix(data, dtype=None):
    """``data`` as a matrix, without a copy of an array or a matrix.

    See https://numpy.org/doc/stable/reference/generated/numpy.asmatrix.html"""
    return matrix(data, dtype=dtype, copy=False)


def _blocks(text, gdict, ldict):
    """``'A,B; C,D'`` with the names looked up in ``ldict``, then ``gdict``."""
    def lookup(name):
        for names in (ldict, gdict):  # ``gdict`` without ``ldict`` is a TypeError, as in NumPy
            if name in names:
                return names[name]
        raise NameError(f"name {name!r} is not defined")

    return concatenate([concatenate([lookup(x) for x in row.replace(",", " ").split()], axis=-1)
                        for row in text.split(";")], axis=0)


def bmat(obj, ldict=None, gdict=None):
    """A matrix of blocks, given as nested lists or as a string of the names of arrays.

    See https://numpy.org/doc/stable/reference/generated/numpy.bmat.html"""
    if isinstance(obj, str):
        if gdict is None:
            frame = sys._getframe().f_back
            gdict, ldict = frame.f_globals, frame.f_locals
        return matrix(_blocks(obj, gdict, ldict))
    if isinstance(obj, (tuple, list)):
        rows = []
        for row in obj:
            if isinstance(row, _Array):  # one row of blocks
                return matrix(concatenate(obj, axis=-1))
            rows.append(concatenate(row, axis=-1))
        return matrix(concatenate(rows, axis=0))
    if isinstance(obj, _Array):
        return matrix(obj)


matrix.__module__ = asmatrix.__module__ = bmat.__module__ = "numers"


def _same(out, args, kwargs):
    return _m(out)


def _along(position, default=None):
    """A reduction's 1-D result as a column if its axis, ``args[position]``, is the last one, else as a row."""
    def made(out, args, kwargs):
        if isinstance(out, tuple):  # ``average(returned=True)``: the sum of the weights stays an array
            mean = made(out[0], args, kwargs)
            return mean, _n.broadcast_to(out[1], mean.shape).copy()
        axis = kwargs.get("axis", args[position] if len(args) > position else default)
        column = isinstance(out, _Array) and out.ndim == 1 and axis in (1, -1)
        return _m(out).T if column else _m(out)

    return made


def _fields(*which):
    """The arrays ``which`` of a tuple result as matrices."""
    def made(out, args, kwargs):
        if not isinstance(out, tuple):  # ``qr(mode="r")`` is a matrix, ``svd(compute_uv=False)`` is not
            return out if out.ndim == 1 else _m(out)
        parts = [_m(x) if i in which else x for i, x in enumerate(out)]
        return type(out)(*parts) if hasattr(out, "_fields") else tuple(parts)

    made.which = which
    return made


def _of_class(of, out, which):
    """The results ``out`` as arrays of the class of ``of``: of a tuple those in ``which``."""
    if which is None or not isinstance(out, tuple):
        return _n._kept(of, out)
    parts = [_n._kept(of, x) if i in which else x for i, x in enumerate(out)]
    return type(out)(*parts) if hasattr(out, "_fields") else tuple(parts)


# The functions that give a matrix for a matrix in NumPy, beside the ufuncs and the methods of ``Array``.
_SAME = ("angle apply_along_axis array_split cumulative_prod cumulative_sum delete diagflat diff dot "
         "empty_like fix flip fliplr flipud full_like gradient hsplit inner isclose isneginf isposinf isreal "
         "kron moveaxis nan_to_num nancumprod nancumsum nanpercentile nanquantile ones_like percentile piecewise "
         "ptp quantile real_if_close roll rollaxis rot90 split tile trim_zeros unstack vsplit zeros_like")
_JOINS = "block column_stack concat concatenate hstack vstack"
# Those that give a scalar, not an array without axes, for an array of a program's own class.
_SCALAR = {"argmax", "argmin", "inner", "nanargmax", "nanargmin", "nanpercentile", "nanquantile", "percentile",
           "quantile", "trace"}
_ALONG = "average median nanargmax nanargmin nanmax nanmean nanmedian nanmin nanprod nanstd nansum nanvar"


def _keeping(function, made=_same, first=0, last=sys.maxsize, joins=False, derived=False):
    """``function``, its result made by ``made`` when an argument from ``first`` up to ``last`` is a matrix (or, if
    it ``joins``, a sequence with one in it), or of the class of an argument that a program ``derived`` from ``Array``."""
    scalar = function.__name__ in _SCALAR

    @functools.wraps(function)
    def keeping(*args, **kwargs):
        out = function(*args, **kwargs)
        of = _n._holder(matrix, args, kwargs, first, last, joins)
        if of is None or kwargs.get("subok") is False:
            return out
        if isinstance(of, matrix):
            return out if derived else made(out, args, kwargs)
        if out is kwargs.get("out") or scalar and not isinstance(out, _Array):
            return out
        return _of_class(of, out, getattr(made, "which", None))

    return keeping


def _keep_matrices(numers):
    """Wraps the functions of the ``numers`` namespace and of ``numers.linalg`` that keep a matrix a matrix."""
    linear = numers["linalg"].__dict__
    table = [(numers, name, {}) for name in _SAME.split()]
    table += [(numers, name, {"joins": True}) for name in _JOINS.split()]
    table += [(numers, name, {"made": _along(1)}) for name in _ALONG.split()]
    table += [(numers, "trapezoid", {"made": _along(3, -1)}), (numers, "append", {"joins": True})]
    table += [(numers, name, {"derived": True}) for name in ["diag", "i0", "ix_", "setdiff1d", "unique", "unique_values"]]
    table += [(numers, name, {"derived": True, "last": 2}) for name in ("geomspace", "linspace", "logspace")]
    table += [(numers, name, {"last": 1}) for name in ("insert", "take_along_axis")]
    table += [(numers, "resize", {"derived": True, "joins": True})]
    table += [(numers, name, {}) for name in ["ediff1d", "meshgrid", "packbits", "unpackbits"]]
    table += [(numers, "extract", {"derived": True, "first": 1}), (numers, "polyval", {"first": 1}),
              (linear, "matrix_transpose", {})]
    table += [(linear, name, {}) for name in ("cholesky", "inv", "matmul", "matrix_power", "pinv")]
    table += [(linear, "multi_dot", {"joins": True}),
              (linear, "solve", {"first": 1, "last": 2}),  # as ``b``
              (linear, "lstsq", {"made": _fields(0, 1), "first": 1, "last": 2}),
              (linear, "qr", {"made": _fields(0, 1)}),
              (linear, "svd", {"made": _fields(0, 2)}),
              (linear, "eig", {"made": _fields(1)}),
              (linear, "eigh", {"made": _fields(1)})]
    made = {}
    for namespace, name, how in table:
        function = namespace[name]
        if function not in made:  # ``concat`` is ``concatenate``
            made[function] = _keeping(function, **how)
            made[function].__module__ = namespace["__name__"]  # pickled by this name
        namespace[name] = made[function]
    vectorize = numers["vectorize"]
    vectorize.__call__ = _keeping(vectorize.__call__, first=1)
