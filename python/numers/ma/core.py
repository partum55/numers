# ruff: noqa: F821, F822
"""``numpy.ma.core`` on the Rust core: ``MaskedArray`` is an ``Array`` with a mask beside it, a ``bool`` ``Array``
(for records one with a ``bool`` for every field) or ``nomask``. Ufuncs, comparisons, reductions, indexing,
sorting, joining, filling and printing run in ``numers::ma``; this module keeps the two together."""

import builtins as _b
import collections.abc as _abc
import functools as _functools
import inspect as _inspect
import warnings as _warnings

import numers as np
from numers import _numers as _n

__all__ = [
    "MAError",
    "MaskError",
    "MaskType",
    "MaskedArray",
    "MaskedConstant",
    "abs",
    "absolute",
    "add",
    "all",
    "allclose",
    "allequal",
    "alltrue",
    "amax",
    "amin",
    "angle",
    "anom",
    "anomalies",
    "any",
    "append",
    "arange",
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctan2",
    "arctanh",
    "argmax",
    "argmin",
    "argsort",
    "around",
    "array",
    "asanyarray",
    "asarray",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bool_",
    "ceil",
    "choose",
    "clip",
    "common_fill_value",
    "compress",
    "compressed",
    "concatenate",
    "conjugate",
    "convolve",
    "copy",
    "correlate",
    "cos",
    "cosh",
    "count",
    "cumprod",
    "cumsum",
    "default_fill_value",
    "diag",
    "diagonal",
    "diff",
    "divide",
    "empty",
    "empty_like",
    "equal",
    "exp",
    "expand_dims",
    "fabs",
    "filled",
    "fix_invalid",
    "flatten_mask",
    "flatten_structured_array",
    "floor",
    "floor_divide",
    "fmod",
    "frombuffer",
    "fromflex",
    "fromfunction",
    "getdata",
    "getmask",
    "getmaskarray",
    "greater",
    "greater_equal",
    "harden_mask",
    "hypot",
    "identity",
    "ids",
    "indices",
    "inner",
    "innerproduct",
    "isMA",
    "isMaskedArray",
    "is_mask",
    "is_masked",
    "isarray",
    "left_shift",
    "less",
    "less_equal",
    "log",
    "log2",
    "log10",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "make_mask",
    "make_mask_descr",
    "make_mask_none",
    "mask_or",
    "masked",
    "masked_array",
    "masked_equal",
    "masked_greater",
    "masked_greater_equal",
    "masked_inside",
    "masked_invalid",
    "masked_less",
    "masked_less_equal",
    "masked_not_equal",
    "masked_object",
    "masked_outside",
    "masked_print_option",
    "masked_singleton",
    "masked_values",
    "masked_where",
    "max",
    "maximum",
    "maximum_fill_value",
    "mean",
    "min",
    "minimum",
    "minmax",
    "assert_array_equal",
    "minimum_fill_value",
    "mod",
    "multiply",
    "mvoid",
    "ndim",
    "negative",
    "nomask",
    "nonzero",
    "not_equal",
    "ones",
    "ones_like",
    "outer",
    "outerproduct",
    "power",
    "prod",
    "product",
    "ptp",
    "put",
    "putmask",
    "ravel",
    "remainder",
    "repeat",
    "reshape",
    "resize",
    "right_shift",
    "round",
    "round_",
    "set_fill_value",
    "shape",
    "sin",
    "sinh",
    "size",
    "soften_mask",
    "sometrue",
    "sort",
    "sqrt",
    "squeeze",
    "std",
    "subtract",
    "sum",
    "swapaxes",
    "take",
    "tan",
    "tanh",
    "trace",
    "transpose",
    "true_divide",
    "var",
    "where",
    "zeros",
    "zeros_like",
]

MaskType = np.bool_
bool_ = np.bool_
nomask = MaskType(False)


class _NoValueType:
    """The default of an argument for which ``None`` means something."""

    def __repr__(self):
        return "<no value>"


_NoValue = _NoValueType()


class MaskedArrayFutureWarning(FutureWarning):
    """Behaviour of masked arrays that will change."""


class MAError(Exception):
    """An error of masked arrays."""


class MaskError(MAError):
    """An error of a mask."""


def _rm(m):
    """A mask for the Rust core: ``None`` for ``nomask``."""
    return None if m is nomask or m is None else m


def _wm(m):
    """A mask from the Rust core: ``nomask`` for ``None``."""
    return nomask if m is None else m


def _pair(x):
    """``(data, mask)`` of ``x`` for the Rust core; Python numbers stay numbers."""
    if isinstance(x, MaskedArray):
        return x._data, _rm(x._mask)
    if isinstance(x, (_b.bool, int, float, complex)):
        return x, None
    return np.asarray(x), _rm(getattr(x, "_mask", nomask))


_view = np.Array.view


def _bare(x):
    """The data of a masked array as a plain ``Array`` on the same memory."""
    return _view(x)


def _class_of(like):
    return type(like) if isinstance(like, MaskedArray) and not isinstance(like, (MaskedConstant, mvoid)) \
        else MaskedArray


def _new(data, mask=None, like=None, cls=None):
    """A ``MaskedArray`` of a data array and a mask from the Rust core, with the attributes of ``like``."""
    r = _view(data, cls or _class_of(like))
    r._data, r._mask = data, nomask if mask is None else mask
    if isinstance(like, MaskedArray):
        r._update_from(like)
    if data.dtype.names is not None:
        r._records()
    return r


def _out(data, mask=None, like=None):
    """``_new``, but a 0-d result is a scalar, or ``masked``."""
    if data.ndim == 0:
        if mask is not None and _b.bool(mask):
            return masked
        return data[()]
    return _new(data, mask, like)


def _fill(value, dtype):
    """``value`` as a fill value for the Rust core: a 0-d array of ``dtype`` (or an array, element by element)."""
    return None if value is None else _n._ma_check_fill(value, dtype)


def _fill_or_default(value, dtype):
    """A fill value of another dtype as one of ``dtype``; ``None``, the default, where it cannot be."""
    try:
        return _n._ma_check_fill(value, dtype)
    except (TypeError, ValueError, OverflowError, NotImplementedError):
        return None


# Elementwise functions --------------------------------------------------------------------------------


_REDUCTIONS = {"add": "sum", "multiply": "prod", "maximum": "max", "minimum": "min", "logical_and": "all",
               "logical_or": "any"}


class _MaskedUfunc:
    """A masked ufunc: masked where an operand is, and where the ufunc is out of its domain."""

    def __init__(self, name, nin):
        self.__name__ = name
        self.nin = nin
        self.__doc__ = f"The masked ``{name}``."

    def __str__(self):
        return f"Masked version of {getattr(np, self.__name__)}"

    def __call__(self, *args, **kwargs):
        if len(args) != self.nin:
            raise TypeError(f"{self.__name__} takes {self.nin} arguments")
        if kwargs:
            return MaskedArray.__numers_ufunc__(self.__name__, args, kwargs)
        like = next((a for a in args if isinstance(a, MaskedArray)), None)
        return _out(*_n._ma_ufunc(self.__name__, *(_pair(a) for a in args)), like)

    def reduce(self, target, axis=0, dtype=None):
        """The reduction of ``target`` along ``axis`` over the unmasked elements."""
        kind = _REDUCTIONS.get(self.__name__)
        if kind is None:
            raise NotImplementedError(f"numers.ma.{self.__name__}.reduce")
        return _reduce(kind, asanyarray(target), axis, dtype=dtype)

    def accumulate(self, target, axis=0):
        """``cumsum`` or ``cumprod`` along ``axis``."""
        if self.__name__ not in ("add", "multiply"):
            raise NotImplementedError(f"numers.ma.{self.__name__}.accumulate")
        t = asanyarray(target)
        return _new(*_n._ma_cumulate(t._data, _rm(t._mask), axis, self.__name__ == "multiply"), t)

    def outer(self, a, b):
        """The ufunc of every element of ``a`` with every element of ``b``."""
        a, b = asanyarray(a), asanyarray(b)
        return self(a.reshape(a.shape + (1,) * b.ndim) if b.ndim else a, b)


def _ufunc(name, nin):
    return _MaskedUfunc(name, nin)


for _name in ("sqrt", "log", "log2", "log10", "exp", "sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh",
              "cosh", "tanh", "arcsinh", "arccosh", "arctanh", "absolute", "fabs", "negative", "floor", "ceil",
              "conjugate", "logical_not"):
    globals()[_name] = _ufunc(_name, 1)
for _name in ("add", "subtract", "multiply", "divide", "true_divide", "floor_divide", "remainder", "fmod",
              "power", "hypot", "arctan2", "equal", "not_equal", "less", "less_equal", "greater",
              "greater_equal", "logical_and", "logical_or", "logical_xor", "bitwise_and", "bitwise_or",
              "bitwise_xor", "left_shift", "right_shift"):
    globals()[_name] = _ufunc(_name, 2)
abs = absolute
mod = remainder


def _shift(name):
    f = _ufunc(name, 2)
    return _signature("(a, n)", lambda a, n: f(a, n), name, f"``numers.{name}``, masked where ``a`` is.")


def _power(a, b, third=None):
    """``a`` to the power ``b``, masked where the result is not finite."""
    if third is not None:
        raise MaskError("3-argument power not supported.")
    return _ufunc("power", 2)(a, b)


class _Extremum(_MaskedUfunc):
    """``maximum`` and ``minimum``: of two arrays elementwise, or of one along ``axis``."""

    def __call__(self, a, b=None, **kwargs):
        if b is None:
            return _reduce("max" if self.__name__ == "maximum" else "min", asanyarray(a), None)
        return _MaskedUfunc.__call__(self, a, b)

    def reduce(self, target, axis=_NoValue):
        """The extremum along ``axis``; of all elements by default, as in NumPy."""
        target = asanyarray(target)
        if axis is _NoValue:
            axis = None
            if target.ndim > 1:
                name = self.__name__
                _warnings.warn(f"In the future the default for ma.{name}.reduce will be axis=0, not the current None, "
                               f"to match np.{name}.reduce. Explicitly pass 0 or None to silence this warning.",
                               MaskedArrayFutureWarning, stacklevel=2)
        return _MaskedUfunc.reduce(self, target, axis)


maximum = _Extremum("maximum", 2)
minimum = _Extremum("minimum", 2)


def angle(z, deg=False):
    """The angle of complex numbers, masked where ``z`` is."""
    return _apply_data(lambda d: np.angle(d, deg), z)


def _apply_data(f, x):
    """``f`` of the data of ``x``, with the mask of ``x``."""
    x = asanyarray(x)
    return _out(np.asarray(f(x._data)), _rm(x._mask), x)


# Reductions -------------------------------------------------------------------------------------------


def _stays_2d(x, axis, keepdims):
    """``keepdims`` of a reduction: those of a matrix along an axis stay 2-D."""
    return _flag(keepdims) or axis is not None and issubclass(x._baseclass, np.matrix)


def _reduce(kind, x, axis=None, dtype=None, out=None, keepdims=False, ddof=0):
    d, m = _n._ma_reduce(kind, x._data, _rm(x._mask), axis, _stays_2d(x, axis, keepdims), ddof, dtype)
    if kind in ("argmin", "argmax"):
        if out is not None:
            out[...] = d
            return out
        return d[()] if d.ndim == 0 else d
    # The other reductions are of the filled array, which has no fill value to pass on.
    like = x if kind in ("var", "std") else None
    if out is None:
        return _out(d, m, like)
    return _into(out, d, m, kind)


def _flag(keepdims):
    return keepdims is not _NoValue and _b.bool(keepdims)


_LOST = "Masked data information would be lost in one or more location."


def _into(out, d, m, kind):
    """A result ``(d, m)`` written to ``out``, as each reduction of NumPy does it."""
    gone = m is not None and _b.bool(m.any())
    if not isinstance(out, MaskedArray):
        if gone and (kind in ("min", "max", "ptp") or kind in ("var", "std") and d.ndim == 0):
            if out.dtype.kind in "biu":
                raise MaskError(_LOST)
            np.copyto(out, d, casting="unsafe")
            np.copyto(out, np.nan, where=m)
        else:
            np.copyto(out, d, casting="unsafe")
        return out
    np.copyto(out._data, d, casting="unsafe")
    if m is not None:
        out.__setmask__(m)
    elif out._mask is not nomask:
        out._mask[...] = False
    return out


# The masked array -------------------------------------------------------------------------------------


def _scan(seq):
    """Lists holding masked values: their data (NaN for ``masked``) and mask, or ``None``."""
    found = False

    def walk(x):
        nonlocal found
        if isinstance(x, (list, tuple)):
            parts = [walk(e) for e in x]
            return type(x)([p[0] for p in parts]), type(x)([p[1] for p in parts])
        if isinstance(x, MaskedArray):
            found = True
            if x is masked:
                return float("nan"), True
            return x._data if x.ndim else x._data[()], getmaskarray(x) if x.ndim else getmaskarray(x)[()]
        return x, np.zeros(x.shape, dtype=bool) if isinstance(x, np.Array) and x.ndim else False

    try:
        data, mask = walk(seq)
    except TypeError:  # a named tuple
        return None
    return (data, mask) if found else None


class MaskedIterator:
    """``MaskedArray.flat``: the elements one after another, with their mask."""

    def __init__(self, ma):
        self.ma = ma
        self.dataiter = ma._data.flat
        self.maskiter = None if ma._mask is nomask else ma._mask.flat

    def __iter__(self):
        return self

    def _element(self, d, m):
        if isinstance(d, np.void) and d.dtype.names is not None:
            return mvoid(d, mask=m, hardmask=self.ma._hardmask)
        return masked if m is not nomask and m else d

    def __getitem__(self, key):
        d = self.dataiter[key]
        m = nomask if self.maskiter is None else self.maskiter[key]
        if isinstance(d, np.Array):
            if issubclass(self.ma._baseclass, np.matrix):
                d = d.view(np.matrix)
                m = m if m is nomask else m.reshape(d.shape)
            return _new(d, _rm(m), self.ma)
        return self._element(d, m)

    def __setitem__(self, key, value):
        self.dataiter[key] = getdata(value)
        if self.maskiter is not None:
            self.maskiter[key] = getmaskarray(value)

    def __next__(self):
        return self._element(next(self.dataiter), nomask if self.maskiter is None else next(self.maskiter))

    def __len__(self):
        return self.ma.size


def _plain(a):
    return _bare(a) if isinstance(a, MaskedArray) else a


class MaskedArray(np.Array):
    """An array with a mask: ``True`` in the mask marks an element as missing (invalid)."""

    __array_priority__ = 15
    __hash__ = None
    # What an array has until something sets it.
    _mask = nomask
    _fill_value = None
    _hardmask = False
    _sharedmask = False
    _isfield = False
    _baseclass = np.Array
    _numers_own = True  # makes its results itself: see `derived_class` in Rust
    # A view of an array as a masked one has its data; ``_new`` puts it there itself.
    _data = _functools.cached_property(lambda self: _view(self))

    def __new__(cls, data=None, mask=nomask, dtype=None, copy=False, subok=True, ndmin=0, fill_value=None,
                keep_mask=True, hard_mask=None, shrink=True, order=None):
        old, plain, copy = nomask, data, True if copy else None
        if isinstance(data, MaskedArray):
            old, plain = data._mask, _view(data, data._baseclass)
            if isinstance(old, np.void):
                old = np.array(old)
        elif isinstance(data, (list, tuple)):
            scanned = _scan(data) if keep_mask and mask is nomask else None
            if scanned is not None:
                plain, old = scanned
        elif not isinstance(data, np.Array):
            old = getattr(data, "_mask", nomask)
        d = np.array(plain, dtype=dtype, copy=copy, order=order or "K", ndmin=ndmin)
        if d is plain:
            d = _view(d)
        if isinstance(plain, np.Array) and type(plain) is not np.Array:
            d = _view(d, type(plain))
        names = d.dtype.names
        mdtype = MaskType if names is None else make_mask_descr(d.dtype)
        if isinstance(old, (list, tuple)):
            old = np.array(old, dtype=mdtype)
            if names is None and not old.any():
                old = nomask
        if old is not nomask:
            old = old.astype(mdtype, copy=False).reshape(d.shape)
        shared = copy is None
        if mask is nomask:
            if not keep_mask:
                m, shared = nomask if shrink else np.zeros(d.shape, dtype=mdtype), False
            else:
                m = old.copy() if copy and old is not nomask else old
        else:
            m = _fit_mask(mask, d, mdtype, copy)
            if old is not nomask and keep_mask:
                m, shared = _n._ma_mask_or(old, m, False), False
        kind = type(data) if subok and isinstance(data, cls) and not isinstance(data, (MaskedConstant, mvoid)) else cls
        self = _new(d, _rm(m), data if isinstance(data, MaskedArray) else None, kind)
        self._sharedmask = shared
        if type(d) is not np.Array:
            self._baseclass = type(d)
        if fill_value is not None:
            self._fill_value = _n._ma_check_fill(fill_value, d.dtype)
        if hard_mask is not None:
            self._hardmask = _b.bool(hard_mask)
        return self

    def _update_from(self, obj):
        """Takes the fill value, the hardness of the mask and the notes of ``obj``."""
        fill = obj._fill_value
        if fill is not None:
            self._fill_value = fill if obj.dtype == self.dtype else _fill_or_default(fill, self.dtype)
        if obj._hardmask:
            self._hardmask = True
        if obj._baseclass is not np.Array:
            self._baseclass = obj._baseclass
            if type(self._data) is np.Array:
                self._data = _view(self._data, obj._baseclass)
        info = obj.__dict__.get("_info")
        if info:
            self._info = dict(info)

    def _records(self):
        """Arrays of records always have a mask and a fill value."""
        if self._mask is nomask:
            self._mask = make_mask_none(self.shape, self.dtype)
        if self._fill_value is None:
            self._fill_value = _n._ma_check_fill(None, self.dtype)

    @property
    def _optinfo(self):
        """Notes on the array that results of it take along."""
        return self.__dict__.setdefault("_info", {})

    _basedict = _optinfo

    @staticmethod
    def __numers_ufunc__(name, args, kwargs):
        """A ``numers`` ufunc called with a masked array: the masked ufunc of the same name, its
        result written to ``out`` if one is given."""
        out = kwargs.pop("out", None)
        if isinstance(out, tuple) and len(out) == 1:
            out = out[0]
        where = kwargs.get("where")
        if isinstance(where, MaskedArray):
            kwargs["where"] = where.filled(False)
        like = next((a for a in args if isinstance(a, MaskedArray)), None)
        if name == "matmul" and not kwargs and out is None:
            return dot(*args)
        ops = [_plain(a) for a in args]
        if out is not None:
            kwargs["out"] = tuple(o if o is None else _plain(o) for o in out) if isinstance(out, tuple) else _plain(out)
        r = getattr(np, name)(*ops, **kwargs)
        r = r if isinstance(r, tuple) else np.asarray(r)
        masks = [np.asarray(m) for m in map(getmask, args) if m is not nomask]
        m = _wm(_n._ma_wrap_ufunc(name, None if isinstance(r, tuple) else r, tuple(ops), masks))
        full = lambda d: None if m is nomask else m if m.shape == d.shape else np.broadcast_to(m, d.shape).copy()
        if isinstance(r, tuple):
            return tuple(_out(np.asarray(d), full(np.asarray(d)), like) for d in r)
        if out is None:
            return _out(np.asarray(r), full(np.asarray(r)), like)
        if isinstance(out, MaskedArray):
            out._mask = _wm(full(out._data))
            if out._mask is m and m is not nomask:
                out._mask = m.copy()
            out._sharedmask = False
        return out

    # Attributes

    def setflags(self, write=None, align=None, uic=None):
        """Sets the flags of the array and of its data; the mask stays writeable.

        See https://numpy.org/doc/stable/reference/generated/numpy.ndarray.setflags.html
        """
        np.Array.setflags(self, None, align, uic)
        if write is None:
            return
        data = self._data
        if not isinstance(data, np.Array):  # a record
            data = self.__dict__["_data"]
        # Whichever of the two is a view of the other comes after it.
        for a in (self, data) if data.base is self else (data, self):
            np.Array.setflags(a, write)

    @property
    def data(self):
        """The data, masked elements included."""
        return self._data

    @property
    def mask(self):
        """The mask: ``True`` where an element is masked, or ``nomask``."""
        if self._mask is nomask and self.dtype.names is not None:
            self._records()
        m = self._mask
        return m.view() if isinstance(m, np.Array) else m

    @mask.setter
    def mask(self, value):
        self.__setmask__(value)

    def __setmask__(self, mask, copy=False):
        """Sets the mask in place, repeating ``mask`` if it is shorter; a hard mask only grows."""
        if self._mask is nomask:
            if mask is nomask:
                return
            self._mask = make_mask_none(self.shape, self.dtype)
        now = self._mask
        if isinstance(mask, MaskedArray):
            mask = True if mask is masked else mask._data
        mask = _as_mask(mask, now.dtype)
        if self._hardmask:
            mask = _n._ma_mask_or(now, mask, False)
        if mask.ndim == 0 or mask.shape == now.shape:
            now[...] = mask
        else:
            now.flat = mask

    _set_mask = __setmask__

    @property
    def recordmask(self):
        """The mask of whole records: ``True`` where every field is masked."""
        return self._mask if self._mask is nomask else _n._ma_record_mask(self._mask)

    @recordmask.setter
    def recordmask(self, mask):
        raise NotImplementedError("Coming soon: setting the mask per records!")

    @property
    def baseclass(self):
        """The class of the data."""
        return self._baseclass

    @property
    def sharedmask(self):
        """Whether another array may use the mask too."""
        return self._sharedmask

    @property
    def hardmask(self):
        """Whether the mask is hard: assigning to masked elements does not unmask them."""
        return self._hardmask

    def harden_mask(self):
        """Makes the mask hard: assigning to masked elements does not unmask them."""
        self._hardmask = True
        return self

    def soften_mask(self):
        """Makes the mask soft: assigning to masked elements unmasks them."""
        self._hardmask = False
        return self

    def unshare_mask(self):
        """Gives the array a mask of its own."""
        if self._sharedmask:
            if self._mask is not nomask:
                self._mask = self._mask.copy()
            self._sharedmask = False
        return self

    def shrink_mask(self):
        """Makes the mask ``nomask`` if nothing is masked."""
        self._mask = _shrink_mask(self._mask)
        return self

    @property
    def fill_value(self):
        """The value ``filled`` puts in place of masked elements."""
        if self._fill_value is None:
            self._fill_value = _n._ma_check_fill(None, self.dtype)
        return self._fill_value[()]

    @fill_value.setter
    def fill_value(self, value=None):
        target = _n._ma_check_fill(value, self.dtype)
        if target.ndim:
            _warnings.warn("Non-scalar arrays for the fill value are deprecated. Use arrays with scalar values "
                           "instead. The filled function still supports any array as `fill_value`.",
                           DeprecationWarning, stacklevel=2)
        now = self._fill_value
        if now is None or now.dtype != target.dtype or now.shape != target.shape:
            self._fill_value = target
        else:  # in place: the fill value of a field is part of that of the records
            now[...] = target

    get_fill_value = fill_value.fget
    set_fill_value = fill_value.fset

    def _set_shape(self, shape):
        np.Array.shape.__set__(self, shape)
        self._data = _view(self, self._baseclass)
        if self._mask is not nomask:
            self._mask = self._mask.reshape(self.shape)

    shape = property(np.Array.shape.__get__, _set_shape, doc="The lengths of the axes.")

    def _set_dtype(self, dtype):
        _warnings.warn("Setting the dtype on a MaskedArray has been deprecated in NumPy 2.5.\n"
                       "Instead of changing the dtype on an array x, create a new array with x.view(new_dtype)",
                       DeprecationWarning, stacklevel=2)
        new = self.view(dtype)
        self._view_of(new._data)
        self._data, self._fill_value = new._data, new._fill_value
        if self._mask is not nomask:
            self._mask = new._mask

    dtype = property(np.Array.dtype.__get__, _set_dtype, doc="The dtype of the elements.")

    @property
    def T(self):
        """The transposed array."""
        return self.transpose()

    @property
    def mT(self):
        """The array with its last two axes swapped."""
        if self.ndim < 2:
            raise ValueError("matrix transpose with ndim < 2 is undefined")
        return self.swapaxes(-1, -2)

    def _part(self, d):
        r = _new(d, None, None, type(self))
        r.__setmask__(self._mask)
        return r

    @property
    def real(self):
        """The real part, with a copy of the mask."""
        return self._part(self._data.real)

    @property
    def imag(self):
        """The imaginary part, with a copy of the mask."""
        return self._part(self._data.imag)

    get_real, get_imag = real.fget, imag.fget

    @property
    def flat(self):
        """An iterator over the elements that can be indexed and assigned to."""
        return MaskedIterator(self)

    @flat.setter
    def flat(self, value):
        self._data.flat = getdata(value)
        m = getmask(value)
        if self._mask is nomask:
            if m is nomask:
                return
            self._mask = make_mask_none(self.shape, self.dtype)
        self._mask.flat = _as_mask(False if m is nomask else m, self._mask.dtype)

    def ids(self):
        """The addresses of the data and of the mask."""
        at = lambda a: a.__array_interface__["data"][0]
        return at(self._data), id(nomask) if self._mask is nomask else at(self._mask)

    def iscontiguous(self):
        """Whether the data lies in one piece in C order."""
        return self._data.flags["C_CONTIGUOUS"]

    # Conversions

    def filled(self, fill_value=None):
        """The data with masked elements replaced by ``fill_value``, or the fill value."""
        if self._mask is nomask:
            return self._data
        fill = self._fill_value if fill_value is None else _n._ma_check_fill(fill_value, self.dtype)
        if fill is None:
            fill = _n._ma_check_fill(None, self.dtype)
        if self is masked:
            return np.asarray(fill)
        r = _n._ma_filled(self._data, self._mask, fill)
        return r if self._baseclass is np.Array else _view(r, self._baseclass)

    def compressed(self):
        """The unmasked elements, as a 1-d array."""
        r = _n._ma_compressed(self._data, _rm(self._mask))
        return r if self._baseclass is np.Array else _view(r, self._baseclass)

    def count(self, axis=None, keepdims=_NoValue):
        """How many elements are not masked along ``axis``."""
        if self is masked:
            return 0
        if self.ndim == 0 and axis == 0:
            axis = None
        n = _n._ma_count(self._data, _rm(self._mask), axis, _stays_2d(self, axis, keepdims))
        # NumPy counts without a mask in arrays it fills, which stay arrays without axes.
        return np.asarray(n) if self._mask is nomask and axis is not None else n

    def tolist(self, fill_value=None):
        """Nested lists of the elements, ``None`` where masked."""
        if fill_value is not None:
            return self.filled(fill_value).tolist()
        data = self._data.tolist()
        if self._mask is nomask:
            return data
        return _mask_list(data, self._mask.tolist())

    def tobytes(self, fill_value=None, order="C"):
        """The bytes of the filled array."""
        return self.filled(fill_value).tobytes(order=order)

    def tofile(self, fid, sep="", format="%s"):
        """Not implemented, as in NumPy."""
        raise NotImplementedError("MaskedArray.tofile() not implemented yet.")

    def toflex(self):
        """An array of records with the fields ``_data`` and ``_mask``."""
        mask = getmaskarray(self)
        r = np.empty(self.shape, dtype=[("_data", self.dtype), ("_mask", mask.dtype)])
        r["_data"], r["_mask"] = self._data, mask
        return r

    torecords = toflex

    def __array__(self, dtype=None, copy=None):
        return np.Array.__array__(self, dtype, copy=copy)

    def __bool__(self):
        return _b.bool(self._data)

    def __int__(self):
        if self.size > 1:
            raise TypeError("Only length-1 arrays can be converted to Python scalars")
        if self._mask:
            raise MaskError("Cannot convert masked element to a Python int.")
        return int(self._data.item())

    def __float__(self):
        if self.size > 1:
            raise TypeError("Only length-1 arrays can be converted to Python scalars")
        if self._mask:
            _warnings.warn("Warning: converting a masked element to nan.", UserWarning, stacklevel=2)
            return float("nan")
        return float(self._data.item())

    def __complex__(self):
        return complex(self._data)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __contains__(self, value):
        return _b.bool(np.any(filled(self == value, False)))

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo=None):
        import copy
        r = _new(_view(self, self._baseclass).copy(), None if self._mask is nomask else self._mask.copy(), self)
        if memo is not None:
            memo[id(self)] = r
        if self._fill_value is not None:
            r._fill_value = self._fill_value.copy()
        if "_info" in self.__dict__:
            r._info = copy.deepcopy(self._info, memo)
        return r

    def __reduce__(self):
        state = {k: v for k, v in self.__dict__.items() if k not in ("_data", "_mask")}
        return _rebuild, (type(self), self._data, _rm(self._mask), state)

    # Indexing

    def __getitem__(self, key):
        key = _key(key)
        if self.dtype.names is not None:
            return self._get_records(key)
        if issubclass(self._baseclass, np.matrix):
            return self._get_matrix(key)
        d, m, item = _n._ma_getitem(self._data, _rm(self._mask), key)
        if item:
            return masked if m is not None and _b.bool(m) else d[()]
        r = _new(d, m, self)
        r._sharedmask = True
        return r

    def _get_matrix(self, key):
        d, m = self._data[key], getmaskarray(self)[key]  # the data stays 2-D, and the mask with it
        if not isinstance(d, np.Array):
            return masked if m else d
        r = _new(d, None if self._mask is nomask else m.reshape(d.shape), self)
        r._sharedmask = True
        return r

    def _get_records(self, key):
        self._records()
        d, m = self._data[key], getmaskarray(self)[key]
        if isinstance(d, np.void):
            r = mvoid(d, mask=m, hardmask=self._hardmask)
            r._fill_value = self._fill_value
            return r
        field = isinstance(key, str) or isinstance(key, list) and key and _b.all(isinstance(k, str) for k in key)
        if not isinstance(d, np.Array):
            return masked if m else d
        if not field:
            r = _new(d, m, self)
        else:
            r = _new(d, m, None, _class_of(self))
            fill = self._fill_value[key]
            if fill.ndim:
                if not (fill == fill.ravel()[0]).all():
                    _warnings.warn(f"Upon accessing multidimensional field {key!s}, need to keep dimensionality of "
                                   "fill_value at 0. Discarding heterogeneous fill_value and setting all to "
                                   f"{fill[0]!s}.", stacklevel=3)
                fill = fill.ravel()[:1].reshape(())
            r._fill_value, r._hardmask, r._isfield = fill, self._hardmask, True
        r._sharedmask = True
        return r

    def __setitem__(self, key, value):
        if self is masked:
            raise MaskError("Cannot alter the masked element.")
        masked_key = isinstance(key, MaskedArray) and not isinstance(value, MaskedArray)
        key = _key(key)
        if self.dtype.names is not None:
            return self._set_records(key, value)
        if value is masked:
            vd, vm = None, None
        elif isinstance(value, MaskedArray):
            vd, vm = value._data, _rm(value._mask)
        elif isinstance(value, (list, tuple)):
            found = _scan(value)
            vd, vm = (value, None) if found is None else (np.array(found[0]), np.array(found[1], dtype=bool))
        else:
            vd, vm = value, None
        self._mask = _wm(_n._ma_setitem(self._data, _rm(self._mask), key, vd, vm, self._hardmask, masked_key))

    def _set_records(self, key, value):
        self._records()
        data, mask = self._data, self._mask
        if value is masked:
            mask[key] = True
            return
        if isinstance(value, MaskedArray):
            vd, vm = value._data, value._mask
        else:
            found = _scan(value) if isinstance(value, (list, tuple)) else None
            vd, vm = (value, nomask) if found is None else found
        if self._hardmask and not isinstance(key, str):
            if not (hasattr(key, "dtype") and key.dtype == MaskType):
                raise NotImplementedError("Flexible 'hard' masks are not yet supported.")
            key = np.logical_and(key, np.logical_not(_n._ma_record_mask(mask)))
            data[key] = vd
            return
        data[key] = vd
        mask[key] = False if vm is nomask else vm

    def put(self, indices, values, mode="raise"):
        """Sets the flat ``indices`` to ``values``, with their mask."""
        values = asanyarray(values)
        if self._hardmask and self._mask is not nomask:
            keep = np.asarray(indices).ravel()
            free = ~self._mask.ravel()[keep]
            indices, values = keep[free], resize(values, keep.shape)[free]
        self._data.put(indices, values._data, mode=mode)
        if self._mask is nomask and values._mask is nomask:
            return
        m = getmaskarray(self)
        m.put(indices, getmaskarray(values), mode=mode)
        self._mask = _shrink_mask(m)

    def _numers_wrap(self, data):
        """``data``, made element by element from this array, with its mask."""
        return _new(data, None if self._mask is nomask else self._mask.copy(), self)

    # Shape

    def _map(self, f):
        r = _new(f(self._data), None if self._mask is nomask else f(self._mask), self)
        r._sharedmask = self._sharedmask
        return r

    def reshape(self, *s, order="C", **kwargs):
        """The array in another shape, a view of the data and the mask where it can be."""
        return self._map(lambda a: a.reshape(*s, order=order, **kwargs))

    def ravel(self, order="C"):
        """The array in one dimension, a view where it can be."""
        if order in "kKaA":
            order = "F" if self.flags.f_contiguous and not self.flags.c_contiguous else "C"
        return self._map(lambda a: a.ravel(order))

    def flatten(self, order="C"):
        """A copy in one dimension."""
        return self._map(lambda a: a.flatten(order))

    def transpose(self, *axes):
        """The array with its axes reversed, or in the order of ``axes``."""
        return self._map(lambda a: a.transpose(*axes))

    def swapaxes(self, axis1, axis2):
        """The array with two axes swapped."""
        return self._map(lambda a: a.swapaxes(axis1, axis2))

    def squeeze(self, axis=None):
        """The array without its axes of length 1."""
        return self._map(lambda a: a.squeeze(axis))

    def repeat(self, repeats, axis=None):
        """Every element ``repeats`` times."""
        return self._map(lambda a: a.repeat(repeats, axis))

    def take(self, indices, axis=None, out=None, mode="raise"):
        """The elements at ``indices`` along ``axis``, masked where the index is too."""
        at = indices._data if isinstance(indices, MaskedArray) else indices
        d, m = _n._ma_take(self._data, _rm(self._mask), at, _rm(getmask(indices)), axis, mode)
        m = _wm(m)
        if out is not None:
            np.copyto(getdata(out), d, casting="unsafe")
            if isinstance(out, MaskedArray):
                out.__setmask__(m)
            return out
        return self._scalar(d, m)

    def _scalar(self, d, m=nomask):
        """The array ``d``, ``m``; a scalar or ``masked`` if it has no axes."""
        r = _new(d, None if m is nomask else np.asarray(m), None, _class_of(self))
        return r[()] if d.ndim == 0 else r

    def diagonal(self, offset=0, axis1=0, axis2=1):
        """The diagonal of the array."""
        return self._map(lambda a: a.diagonal(offset, axis1, axis2))

    def compress(self, condition, axis=None, out=None):
        """The elements along ``axis`` where ``condition`` is true."""
        cond = getdata(condition)
        if out is not None:
            np.compress(cond, self._data, axis, out=getdata(out))
        return self._map(lambda a: np.compress(cond, a, axis))

    def choose(self, *choices, out=None, mode="raise"):
        """The elements of ``choices`` that the array picks."""
        choices = choices[0] if len(choices) == 1 else choices
        return self._numers_wrap(np.asarray(np.choose(self._data, choices, out=out, mode=mode)))

    def copy(self, order="C"):
        """A copy of the data and the mask."""
        return self._map(lambda a: a.copy(order))

    def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
        """The array in another dtype, with a copy of the mask; the fill value goes along if it can."""
        d = self._data.astype(dtype, order=order, casting=casting, copy=copy)
        if not subok:
            return np.asarray(d)
        if not copy and d.dtype == self.dtype and np.shares_memory(d, self._data):
            return self
        m = None
        if self._mask is not nomask:
            m = self._mask.astype(make_mask_descr(d.dtype), order="F" if d.flags.f_contiguous else "C", copy=True)
        return _new(d, m, self)

    def view(self, dtype=None, type=None, fill_value=None):
        """The same memory as another dtype or class of array."""
        if type is None and isinstance(dtype, _b.type) and issubclass(dtype, np.Array):
            dtype, type = None, dtype
        d = _bare(self) if dtype is None else _view(_bare(self), dtype)
        if not isinstance(d, np.Array):  # a class of NumPy's, see ``register_as_ndarray``
            return d
        if type is not None and not issubclass(type, MaskedArray):
            return _view(d, type)
        m = self._mask
        if m is not nomask:
            m = np.array(m) if isinstance(m, np.void) else m.view()
            if dtype is not None:
                m = m.view(make_mask_descr(d.dtype)).reshape(d.shape)
        r = _new(d, _rm(m), self, type or _class_of(self))
        r._sharedmask = True
        if fill_value is not None:
            r._fill_value = _n._ma_check_fill(fill_value, d.dtype)
        elif dtype is not None:
            r._fill_value = None
            if d.dtype.names is not None:
                r._records()
        return r

    def getfield(self, dtype, offset=0):
        """The values of ``dtype`` at byte ``offset`` of every element of the data, with the same mask.

        See https://numpy.org/doc/stable/reference/generated/numpy.ma.MaskedArray.html"""
        d = np.Array.getfield(self._data, dtype, offset)
        m = self._mask
        if m is not nomask:
            mtype = make_mask_descr(d.dtype)
            # A mask of records has a ``bool`` for every field, so theirs is made anew.
            m = m.view() if m.dtype == mtype == MaskType else self.recordmask.astype(mtype)
        r = _new(d, m, self)
        r._sharedmask = True
        return r

    def byteswap(self, inplace=False):
        """The array with the bytes of every number of its data reversed, the mask kept."""
        d = np.Array.byteswap(self._data, inplace)
        if inplace:
            return self
        return _new(d, None if self._mask is nomask else self._mask.copy(), self)

    def resize(self, newshape, refcheck=True, order=False):
        """A masked array cannot be resized in place, as in NumPy."""
        raise ValueError("A masked array does not own its data and therefore cannot be resized.\n"
                         "Use the numpy.ma.resize function instead.")

    # Arithmetic

    def _defers(self, other):
        """Whether ``other`` handles operators with masked arrays itself."""
        if isinstance(other, _b.type(self)):
            return False
        hook = getattr(other, "__array_ufunc__", False)
        if hook is False:
            return self.__array_priority__ < getattr(other, "__array_priority__", -1000000)
        return hook is None

    def __add__(self, o): return NotImplemented if self._defers(o) else add(self, o)
    def __radd__(self, o): return add(o, self)
    def __sub__(self, o): return NotImplemented if self._defers(o) else subtract(self, o)
    def __rsub__(self, o): return subtract(o, self)
    def __mul__(self, o): return NotImplemented if self._defers(o) else multiply(self, o)
    def __rmul__(self, o): return multiply(o, self)
    def __truediv__(self, o): return NotImplemented if self._defers(o) else true_divide(self, o)
    def __rtruediv__(self, o): return true_divide(o, self)
    def __floordiv__(self, o): return NotImplemented if self._defers(o) else floor_divide(self, o)
    def __rfloordiv__(self, o): return floor_divide(o, self)
    def __mod__(self, o): return NotImplemented if self._defers(o) else remainder(self, o)
    def __rmod__(self, o): return remainder(o, self)
    def __pow__(self, o): return NotImplemented if self._defers(o) else power(self, o)
    def __rpow__(self, o): return power(o, self)
    def __and__(self, o): return NotImplemented if self._defers(o) else bitwise_and(self, o)
    def __rand__(self, o): return bitwise_and(o, self)
    def __or__(self, o): return NotImplemented if self._defers(o) else bitwise_or(self, o)
    def __ror__(self, o): return bitwise_or(o, self)
    def __xor__(self, o): return NotImplemented if self._defers(o) else bitwise_xor(self, o)
    def __rxor__(self, o): return bitwise_xor(o, self)
    def __lshift__(self, o): return NotImplemented if self._defers(o) else left_shift(self, o)
    def __rlshift__(self, o): return left_shift(o, self)
    def __rshift__(self, o): return NotImplemented if self._defers(o) else right_shift(self, o)
    def __rrshift__(self, o): return right_shift(o, self)
    def __matmul__(self, o): return NotImplemented if self._defers(o) else dot(self, o)
    def __rmatmul__(self, o): return dot(o, self)
    def __divmod__(self, o): return floor_divide(self, o), remainder(self, o)
    def __rdivmod__(self, o): return floor_divide(o, self), remainder(o, self)
    def __neg__(self): return negative(self)
    def __pos__(self): return self.copy()
    def __abs__(self): return absolute(self)
    def __invert__(self): return _ufunc("invert", 1)(self)

    def _comparison(self, other, name):
        odata, omask = other, getmask(other)
        if omask is not nomask or isinstance(other, MaskedArray):
            odata = getdata(other)
        if isinstance(omask, np.void):
            omask = np.array(omask)
        if self.dtype.names is not None:
            if name not in ("equal", "not_equal"):
                return NotImplemented
            if isinstance(odata, (np.Array, np.void)) and odata.dtype.names is not None:
                pair = np.asarray(_bare(self)), np.asarray(getmaskarray(self))
                return self._bools(*_n._ma_compare_records(name, pair, (np.asarray(odata), _rm(omask))))
        check = getattr(np.Array, _OPERATORS[name])(_bare(self), odata)
        if check is NotImplemented:
            return check
        if self.dtype.names is not None:
            return self._bools(np.asarray(check), self.recordmask)
        return self._bools(*_n._ma_compared(name, check, _rm(self._mask), _rm(omask)))

    def _bools(self, d, m):
        return _out(d, m, self)

    def __eq__(self, o): return self._comparison(o, "equal")
    def __ne__(self, o): return self._comparison(o, "not_equal")
    def __lt__(self, o): return self._comparison(o, "less")
    def __le__(self, o): return self._comparison(o, "less_equal")
    def __gt__(self, o): return self._comparison(o, "greater")
    def __ge__(self, o): return self._comparison(o, "greater_equal")

    def _inplace(self, f, o):
        if self is masked:
            return self
        self._mask = _wm(_n._ma_inplace(f.__name__, self._data, _rm(self._mask), _pair(o)))
        return self

    def __imatmul__(self, o):
        np.matmul(self, o, out=self)
        return self

    def __iadd__(self, o): return self._inplace(add, o)
    def __isub__(self, o): return self._inplace(subtract, o)
    def __imul__(self, o): return self._inplace(multiply, o)
    def __itruediv__(self, o): return self._inplace(true_divide, o)
    def __ifloordiv__(self, o): return self._inplace(floor_divide, o)
    def __imod__(self, o): return self._inplace(remainder, o)
    def __ipow__(self, o): return self._inplace(power, o)
    def __iand__(self, o): return self._inplace(bitwise_and, o)
    def __ior__(self, o): return self._inplace(bitwise_or, o)
    def __ixor__(self, o): return self._inplace(bitwise_xor, o)
    def __ilshift__(self, o): return self._inplace(left_shift, o)
    def __irshift__(self, o): return self._inplace(right_shift, o)

    # Reductions

    def sum(self, axis=None, dtype=None, out=None, keepdims=_NoValue):
        """The sum of the unmasked elements along ``axis``."""
        return _reduce("sum", self, axis, dtype, out, keepdims)

    def prod(self, axis=None, dtype=None, out=None, keepdims=_NoValue):
        """The product of the unmasked elements along ``axis``."""
        return _reduce("prod", self, axis, dtype, out, keepdims)

    product = prod

    def mean(self, axis=None, dtype=None, out=None, keepdims=_NoValue):
        """The mean of the unmasked elements along ``axis``."""
        return _reduce("mean", self, axis, dtype, out, keepdims)

    def var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=_NoValue, mean=_NoValue):
        """The variance of the unmasked elements along ``axis``."""
        return self._spread("var", axis, dtype, out, ddof, keepdims, mean)

    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=_NoValue, mean=_NoValue):
        """The standard deviation of the unmasked elements along ``axis``."""
        return self._spread("std", axis, dtype, out, ddof, keepdims, mean)

    def _spread(self, kind, axis, dtype, out, ddof, keepdims, mean):
        if mean is _NoValue:
            return _reduce(kind, self, axis, dtype, out, keepdims, ddof)
        d = absolute(self - mean) ** 2
        r = d.sum(axis, dtype, keepdims=keepdims) / (d.count(axis, keepdims) - ddof)
        r = sqrt(r) if kind == "std" else r
        return r if out is None else _into(out, getdata(r), _rm(getmask(r)), kind)

    def _extreme(self, kind, axis, out, fill_value, keepdims):
        if fill_value is None or self._mask is nomask:
            return _reduce(kind, self, axis, out=out, keepdims=keepdims)
        r = _reduce(kind, _new(self.filled(fill_value)), axis, keepdims=keepdims)
        if kind in ("argmin", "argmax"):
            if out is not None:
                out[...] = r
                return out
            return r
        m = self._mask.all(axis=axis, keepdims=_flag(keepdims))
        d, m = np.array(getdata(r)), np.asarray(m)
        return _out(d, m) if out is None else _into(out, d, m, kind)

    def min(self, axis=None, out=None, fill_value=None, keepdims=_NoValue):
        """The smallest unmasked element along ``axis``; masked ones count as ``fill_value`` if given."""
        return self._extreme("min", axis, out, fill_value, keepdims)

    def max(self, axis=None, out=None, fill_value=None, keepdims=_NoValue):
        """The largest unmasked element along ``axis``; masked ones count as ``fill_value`` if given."""
        return self._extreme("max", axis, out, fill_value, keepdims)

    def argmin(self, axis=None, fill_value=None, out=None, *, keepdims=_NoValue):
        """The index of the smallest unmasked element along ``axis``."""
        return self._extreme("argmin", axis, out, fill_value, keepdims)

    def argmax(self, axis=None, fill_value=None, out=None, *, keepdims=_NoValue):
        """The index of the largest unmasked element along ``axis``."""
        return self._extreme("argmax", axis, out, fill_value, keepdims)

    def ptp(self, axis=None, out=None, fill_value=None, keepdims=False):
        """The largest minus the smallest unmasked element along ``axis``."""
        r = self.max(axis, None, fill_value, keepdims) - self.min(axis, None, fill_value, keepdims)
        return r if out is None else _into(out, getdata(r), _rm(getmask(r)), "ptp")

    def all(self, axis=None, out=None, keepdims=_NoValue):
        """Whether all unmasked elements along ``axis`` are true."""
        return _reduce("all", self, axis, None, out, keepdims)

    def any(self, axis=None, out=None, keepdims=_NoValue):
        """Whether any unmasked element along ``axis`` is true."""
        return _reduce("any", self, axis, None, out, keepdims)

    def _cumulate(self, axis, dtype, out, multiply):
        x = self if dtype is None else self.astype(dtype)
        d, m = _n._ma_cumulate(x._data, _rm(x._mask), axis, multiply)
        return _new(d, m, None, _class_of(self)) if out is None else _into(out, d, m, "sum")

    def cumsum(self, axis=None, dtype=None, out=None):
        """The running sums along ``axis``, masked elements as 0."""
        return self._cumulate(axis, dtype, out, False)

    def cumprod(self, axis=None, dtype=None, out=None):
        """The running products along ``axis``, masked elements as 1."""
        return self._cumulate(axis, dtype, out, True)

    def anom(self, axis=None, dtype=None):
        """The deviations from the mean along ``axis``."""
        m = self.mean(axis, dtype)
        return self - m if not axis else self - expand_dims(m, axis)

    anomalies = anom

    def trace(self, offset=0, axis1=0, axis2=1, dtype=None, out=None):
        """The sum of the unmasked elements of the diagonal."""
        d = self.diagonal(offset, axis1, axis2)
        return getdata(d.astype(dtype) if dtype is not None else d).sum(axis=-1, out=out) if d._mask is nomask \
            else (d.astype(dtype) if dtype is not None else d).filled(0).sum(axis=-1, out=out)

    def dot(self, b, out=None, strict=False):
        """The product with ``b``, masked elements as 0."""
        return dot(self, b, out=out, strict=strict)

    def nonzero(self):
        """The indices of the unmasked elements that are not zero."""
        return np.nonzero(self.filled(0))

    def clip(self, min=None, max=None, out=None, **kwargs):
        """The elements limited to ``[min, max]``."""
        # Python numbers stay numbers, which do not promote the dtype.
        lo, hi = (v._data if isinstance(v, MaskedArray) else v for v in (min, max))
        d = np.asarray(np.clip(self._data, lo, hi, **kwargs))
        m = None if self._mask is nomask else self._mask.copy()
        if out is not None:
            return _into(out, d, m, "sum")
        return masked if d.ndim == 0 and m is not None and m else _new(d, m, self)

    def round(self, decimals=0, out=None):
        """The elements rounded to ``decimals`` places."""
        d = np.asarray(np.round(self._data, decimals))
        if out is None:
            return _out(d, _rm(self._mask), self)
        return _into(out, d, _rm(self._mask), "sum")

    def conj(self):
        """The complex conjugates of the elements."""
        return conjugate(self)

    conjugate = conj

    def argsort(self, axis=_NoValue, kind=None, order=None, endwith=True, fill_value=None, *, stable=False,
                descending=False):
        """The indices that sort the array along ``axis``, masked elements last (first without ``endwith``)."""
        _no_sort_flags(stable, descending)
        if axis is _NoValue:
            axis = _argsort_axis(self)
        return _n._ma_argsort(self._data, _rm(self._mask), axis, kind, endwith, _fill(fill_value, self.dtype),
                              _names(order))

    def sort(self, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=False, descending=False):
        """Sorts in place, masked elements last (first without ``endwith``)."""
        _no_sort_flags(stable, descending)
        if self is masked:
            return
        d, m = _n._ma_sort(self._data, _rm(self._mask), axis, kind, endwith, _fill(fill_value, self.dtype),
                           _names(order))
        self._data[...] = d.reshape(self.shape)
        if m is not None:
            self._mask[...] = m.reshape(self.shape)

    def partition(self, *args, **kwargs):
        """``Array.partition`` of the data; the mask is ignored."""
        _warnings.warn(f"Warning: 'partition' will ignore the 'mask' of the {type(self).__name__}.", stacklevel=2)
        return np.Array.partition(self, *args, **kwargs)

    def argpartition(self, *args, **kwargs):
        """``Array.argpartition`` of the data; the mask is ignored."""
        _warnings.warn(f"Warning: 'argpartition' will ignore the 'mask' of the {type(self).__name__}.", stacklevel=2)
        return np.Array.argpartition(self, *args, **kwargs)

    # Printing

    def __str__(self):
        return _format(self)

    def __format__(self, spec):
        return format(str(self), spec)

    def __repr__(self):
        name = "array" if self._baseclass is np.Array else self._baseclass.__name__
        prefix = f"masked_{name}("
        dtype = self.dtype
        keys = ["data", "mask", "fill_value"]
        implied = dtype in (np.dtype(np.int64), np.dtype(np.float64), np.dtype(np.complex128), np.dtype(bool))
        if not implied or np.all(self._mask) or self.size == 0:
            keys.append("dtype")
        if _b.all(n == 1 for n in self.shape[:-1]):
            indent = {k: " " * _b.max(2, len(prefix) + 4 - len(k)) for k in keys}
            indent["data"], head = prefix, ""
        else:
            indent, head = dict.fromkeys(keys, "  "), prefix + "\n"
        mask = str(nomask) if self._mask is nomask else np.array2string(
            self._mask, separator=", ", prefix=indent["mask"] + "mask=", suffix=",")
        fill = self.fill_value
        if dtype.kind in "SU" and self._fill_value.dtype.kind == dtype.kind:
            fill = repr(self._fill_value.item())
        else:
            fill = str(fill) if self._fill_value.dtype == dtype else repr(fill)
        name = str(dtype)
        values = {"data": _format(self, ", ", indent["data"] + "data=", ","), "mask": mask, "fill_value": fill,
                  "dtype": name if dtype.names is not None or name.isalnum() else repr(name)}
        return head + ",\n".join(f"{indent[k]}{k}={values[k]}" for k in keys) + ")"


# The arguments of the methods of ``Array`` that differ from those of a masked array, in order.
_ARGUMENTS = {
    "sum": "axis dtype out keepdims initial where", "prod": "axis dtype out keepdims initial where",
    "max": "axis out keepdims initial where", "min": "axis out keepdims initial where",
    "mean": "axis dtype out keepdims where", "any": "axis out keepdims where", "all": "axis out keepdims where",
    "var": "axis dtype out ddof keepdims where", "std": "axis dtype out ddof keepdims where",
    "argmax": "axis out", "argmin": "axis out", "clip": "min max out", "ptp": "axis out keepdims",
    "sort": "axis kind order", "argsort": "axis kind order",
}


class _Methods:
    """The methods of a masked array for ``numers.sum(a, ...)`` and the like, which call them with the arguments of
    ``Array``; those left at their defaults are not passed on."""

    def __init__(self, a):
        self._a = a

    def __getattr__(self, name):
        method = getattr(self._a, name)
        names = _ARGUMENTS.get(name)
        if names is None:
            return method

        def call(*args, **kwargs):
            given = {**dict(zip(names.split(), args)), **kwargs}
            axis = {"axis": given.pop("axis")} if "axis" in given else {}
            return method(**axis, **{k: v for k, v in given.items() if v is not None and v is not False})
        return call


def _numers_like(a, data):
    """The result of ``numers.zeros_like(a)`` and the like: with a copy of the mask of ``a``."""
    m = a._mask
    m = None if m is nomask or data.shape != m.shape else m.astype(make_mask_descr(data.dtype), copy=True)
    return _new(data, m, a)


def _numers_array(a, data):
    """The result of ``numers.array(a, subok=True)``: with the mask of ``a``, in the order of ``data``."""
    if a._mask is nomask:
        return _new(data, None, a)
    order = "F" if data.flags.fnc else "C"
    m = a._mask.astype(make_mask_descr(data.dtype), order=order, copy=True).reshape(data.shape, order="A")
    return _new(data, m, a)


MaskedArray._numers_methods, MaskedArray._numers_like, MaskedArray._numers_array = _Methods, _numers_like, _numers_array


# NumPy's functions that keep or use the mask: ``numers.diff(a)`` and the like call these for a masked array.


def _numers_split(f):
    def split(ary, indices_or_sections, axis=0):
        data = f(ary._data, indices_or_sections, axis)
        masks = [None] * len(data) if ary._mask is nomask else f(ary._mask, indices_or_sections, axis)
        return [_new(d, m, ary) for d, m in zip(data, masks)]
    return split


def _numers_diag(v, k=0):
    # NumPy builds the matrix of a 1-d array anew, without the mask.
    return v.diagonal(k) if v.ndim == 2 else np.diag(v._data, k)


def _numers_fix(x, out=None):
    d = np.asarray(np.fix(x._data, out=None if out is None else getdata(out)))
    m = None if x._mask is nomask else x._mask.copy()
    if out is None:
        return _out(d, m, x)
    if isinstance(out, MaskedArray):
        out.__setmask__(_wm(m))
    return out


def _numers_unique(ar, return_index=False, return_inverse=False, return_counts=False, axis=None, *,
                   equal_nan=True, sorted=True):
    if axis is not None:  # NumPy drops the mask
        return np.unique(ar._data, return_index, return_inverse, return_counts, axis, equal_nan=equal_nan)
    values, first, inverse = _n._ma_unique(_pair(ar))
    extra = [x for x, wanted in ((first, return_index), (inverse, return_inverse)) if wanted]
    if return_counts:
        extra.append(np.bincount(inverse.ravel()))
    return (_new(*values), *extra) if extra else _new(*values)


def _numers_average(a, axis=None, weights=None, returned=False, *, keepdims=False):
    w = None if weights is None else _pair(asanyarray(weights))
    (d, m), total = _n._ma_plain_average(a._data, _rm(a._mask), axis, w, _flag(keepdims))
    avg = _out(d, m, a)
    return (avg, total if total.ndim else total[()]) if returned else avg


def _numers_nan(kind, a, axis, keepdims, ddof, dtype, out, initial=None, where=None):
    if initial is not None or where is not None:
        raise TypeError(f"{kind} of a masked array takes no initial= or where=")
    d, m = _n._ma_nan(kind, a._data, _rm(a._mask), axis, keepdims, ddof, dtype)
    return _out(d, m, a) if out is None else _into(out, d, m, kind[3:])


def _numers_nanarg(a, axis, keepdims, largest, out):
    r = _n._ma_nanarg(a._data, _rm(a._mask), axis, keepdims, largest)
    if out is None:
        return r
    out[...] = r
    return out


def _numers_nancum(a, axis, multiply, dtype, out):
    x = a if dtype is None else a.astype(dtype)
    d, m = _n._ma_nancum(x._data, _rm(x._mask), axis, multiply)
    return _new(d, m, None, _class_of(a)) if out is None else _into(out, d, m, "sum")


def _numers_kron(a, b):
    return _new(*_n._ma_kron(_pair(a), _pair(b)), a if isinstance(a, MaskedArray) else b)


def _numers_gradient(f, *varargs, axis=None, edge_order=1):
    parts = _n._ma_gradient(f._data, _rm(f._mask), *varargs, axis=axis, edge_order=edge_order)
    r = [_new(d, m, f) for d, m in parts]
    return r[0] if len(r) == 1 else tuple(r)


def _numers_argwhere(a):
    return _n._ma_argwhere(a._data, _rm(a._mask))


MaskedArray._numers_functions = {
    "split": _numers_split(np.split), "array_split": _numers_split(np.array_split), "diag": _numers_diag,
    "fix": _numers_fix, "unique": _numers_unique, "average": _numers_average, "_nan": _numers_nan,
    "_nanarg": _numers_nanarg, "_nancum": _numers_nancum, "kron": _numers_kron, "gradient": _numers_gradient,
    "argwhere": _numers_argwhere, "diff": lambda a, *args, **kwargs: diff(a, *args, **kwargs),
}

# Python matches ``case [a, b]`` against sequences only.
_abc.Sequence.register(MaskedArray)

_OPERATORS = {"equal": "__eq__", "not_equal": "__ne__", "less": "__lt__", "less_equal": "__le__",
              "greater": "__gt__", "greater_equal": "__ge__"}


def _rebuild(cls, data, mask, state):
    """An unpickled masked array."""
    base = state.get("_baseclass", np.Array)
    r = _new(data if base is np.Array else _view(data, base), mask, None, cls)
    r.__dict__.update(state)
    return r


def _as_mask(mask, mdtype):
    """``mask`` as an array of the dtype of a mask; for records, one value or list for each of them too."""
    try:
        return np.array(mask, copy=None, dtype=mdtype)
    except TypeError:
        if mdtype.names is None:
            raise
        return np.array([tuple([m] * len(mdtype)) for m in mask], dtype=mdtype)


def _fit_mask(mask, data, mdtype, copy=None):
    """The ``mask=`` of a new array: of the shape of ``data``, repeated if it is one element."""
    if isinstance(mask, MaskedArray):
        mask = True if mask is masked else mask._data
    m = _as_mask(False if mask is None else mask, mdtype)
    if m.shape == data.shape:
        return m.copy() if copy and m is mask else m
    try:
        return _n._ma_new(data, m)[1]
    except ValueError as e:
        if str(e).startswith("Mask and data not compatible"):
            raise MaskError(str(e)) from None
        raise


def _shrink_mask(m):
    return nomask if m is not nomask and m.dtype.names is None and not m.any() else m


def _names(order):
    return [] if order is None else [order] if isinstance(order, str) else list(order)


def _no_sort_flags(stable, descending):
    for name, flag in (("stable", stable), ("descending", descending)):
        if flag:
            raise ValueError(f"`{name}` parameter is not supported for masked arrays.")


def _argsort_axis(a):
    if a.ndim <= 1:
        return -1
    _warnings.warn("In the future the default for argsort will be axis=-1, not the current None, to match its "
                   "documentation and np.argsort. Explicitly pass -1 or None to silence this warning.",
                   MaskedArrayFutureWarning, stacklevel=3)
    return None


def _key(key):
    """An index key with the data of masked arrays in it."""
    if isinstance(key, MaskedArray):
        return key._data
    if isinstance(key, tuple):
        return tuple(k._data if isinstance(k, MaskedArray) else k for k in key)
    return key


def _mask_list(data, mask):
    if isinstance(data, np.Array):  # a field with a shape
        return _mask_list(data.tolist(), mask.tolist()) if mask.any() else data
    if isinstance(data, (list, tuple)):
        return type(data)(_mask_list(d, m) for d, m in zip(data, mask))
    return None if mask else data


def _format(x, sep=" ", prefix="", suffix=""):
    """The elements of ``x`` with ``--`` for masked ones, as NumPy prints masked arrays."""
    data, mask = _bare(x), x._mask
    if not masked_print_option.enabled():
        data, mask = x.filled(), nomask
    if mask is nomask:
        return np.array2string(data, separator=sep, prefix=prefix, suffix=suffix) if sep != " " else str(data)
    if isinstance(mask, np.void):
        mask = np.array(mask)
    if x.ndim == 0 and x.dtype.names is None:
        return str(masked_print_option) if mask else str(data[()])
    # NumPy drops the middle of long axes before it formats the elements.
    width = 100 if x.ndim > 1 else 1500
    for axis, n in enumerate(data.shape):
        if n > width:
            keep = [*range(width // 2), *range(n - width // 2, n)]
            data, mask = data.take(keep, axis=axis), mask.take(keep, axis=axis)
    with np.printoptions(linewidth=np.get_printoptions()["linewidth"] - len(suffix)):
        return _n._ma_format(data, mask, str(masked_print_option), sep, prefix)


class _MaskedPrintOption:
    """What ``str`` shows for masked elements."""

    def __init__(self, display):
        self._display = display
        self._enabled = True

    def display(self):
        return self._display

    def set_display(self, s):
        self._display = s

    def enabled(self):
        return self._enabled

    def enable(self, shrink=1):
        self._enabled = shrink

    def __str__(self):
        return str(self._display)

    __repr__ = __str__


masked_print_option = _MaskedPrintOption("--")


class mvoid(MaskedArray):
    """A record of a masked array: masked fields read as ``masked``."""

    def __new__(cls, data, mask=nomask, dtype=None, fill_value=None, hardmask=False, copy=False, subok=True):
        d = data._a if isinstance(data, np.void) and dtype is None and not copy else np.array(data, dtype=dtype)
        self = _view(d, cls)
        self.__dict__["_data"] = d
        if mask is nomask or isinstance(mask, np.void):
            self._mask = mask
        else:
            self._mask = np.array(mask, dtype=make_mask_descr(d.dtype)).reshape(())[()]
        self._hardmask = hardmask
        self._fill_value = _n._ma_check_fill(fill_value, d.dtype)
        return self

    _data = property(lambda self: self.__dict__["_data"][()], lambda self, d: self.__dict__.update(_data=d))
    data = _data

    def _plain(self):
        """The record as a masked array without dimensions."""
        mask = None if self._mask is nomask else np.array(self._mask)
        r = _new(self.__dict__["_data"], mask, None, MaskedArray)
        r._fill_value = self._fill_value
        return r

    def __getitem__(self, key):
        d, m = self._data[key], self._mask
        if m is nomask:
            return d
        m = m[key]
        if isinstance(m, np.Array):
            return masked_array(d, mask=m, fill_value=self._fill_value[key], hard_mask=self._hardmask)
        return masked if m else d

    def __setitem__(self, key, value):
        self._data[key] = getdata(value)
        if self._mask is nomask:
            self._mask = np.zeros((), dtype=make_mask_descr(self.dtype))[()]
        m = True if value is masked else getattr(value, "_mask", False)
        self._mask[key] = np.logical_or(self._mask[key], m) if self._hardmask else m

    def __str__(self):
        return str(self._data) if self._mask is nomask else _format(self._plain())

    __repr__ = __str__

    def view(self, dtype=None, type=None, fill_value=None):
        """The record as another dtype or class of array."""
        r = self._plain().view(dtype, type, fill_value)
        if _b.type(r) is MaskedArray and MaskedArray not in (dtype, type) and r.dtype.names is not None:
            return mvoid(r._data[()], mask=r._mask[()], hardmask=self._hardmask)
        return r

    def __iter__(self):
        for i in range(len(self)):
            yield self._data[i] if self._mask is nomask or not _b.bool(np.all(self._mask[i])) else masked

    def __len__(self):
        return len(self._data)

    def copy(self, order="C"):
        """A copy of the record and its mask."""
        mask = nomask if self._mask is nomask else np.array(self._mask)[()]
        r = mvoid(np.array(self.__dict__["_data"])[()], mask=mask, hardmask=self._hardmask)
        r._fill_value = self._fill_value
        return r

    __copy__ = copy

    def __deepcopy__(self, memo=None):
        return self.copy()

    def __reduce__(self):
        return mvoid, (self._data, self._mask, None, self._fill_value, self._hardmask)

    def filled(self, fill_value=None):
        """The record with masked fields replaced by ``fill_value``, or the fill value."""
        return self._plain().filled(fill_value)[()]

    def tolist(self):
        """The fields as a tuple, ``None`` where masked."""
        return self._plain().tolist()


class MaskedConstant(MaskedArray):
    """``masked``: the one masked element, which every masked scalar result is."""

    __singleton = None

    @classmethod
    def __ready(cls):
        return cls.__singleton is not None and type(cls.__singleton) is cls

    def __new__(cls):
        if not cls.__ready():
            data, mask = np.array(0.0), np.array(True)
            data.flags.writeable = mask.flags.writeable = False
            self = _view(data, cls)
            self._data, self._mask, self._hardmask = data, mask, False
            cls.__singleton = self
        return cls.__singleton

    def __str__(self):
        return str(masked_print_option)

    def __repr__(self):
        return "masked" if self is MaskedConstant.__singleton else object.__repr__(self)

    def __format__(self, spec):
        if spec:
            _warnings.warn("Format strings passed to MaskedConstant are ignored, but in future may error or produce "
                           "different behavior", FutureWarning, stacklevel=2)
        return str(self)

    def __bool__(self):
        return False

    def _element(self, integer):
        """What ``masked`` is as an element of a plain array: NaN, with a warning."""
        return int(self) if integer else float(self)

    def copy(self, *args, **kwargs):
        """``masked`` itself."""
        return self

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return type(self), ()

    def __setattr__(self, attr, value):
        if type(self).__ready() and self is type(self).__singleton and attr != "_fill_value":
            raise AttributeError(f"attributes of {self!r} are not writeable")
        super().__setattr__(attr, value)


masked = masked_singleton = MaskedConstant()


# Construction -----------------------------------------------------------------------------------------


masked_array = MaskedArray


def array(data, dtype=None, copy=False, order=None, mask=nomask, fill_value=None, keep_mask=True,
          hard_mask=False, shrink=True, subok=True, ndmin=0):
    """A masked array of ``data`` with ``mask``."""
    return MaskedArray(data, mask, dtype, copy, subok, ndmin, fill_value, keep_mask, hard_mask, shrink, order)


def asarray(a, dtype=None, order=None):
    """``a`` as a masked array, without copying where it can."""
    if type(a) is MaskedArray and a._baseclass is np.Array and (dtype is None or np.dtype(dtype) == a.dtype) \
            and a.flags.c_contiguous and order in (None, "C", "A", "K"):
        return _new(a._data, _rm(a._mask), a)
    return MaskedArray(a, dtype=dtype, copy=False, keep_mask=True, subok=False, order=order or "C")


def asanyarray(a, dtype=None, order=None):
    """``a`` as a masked array, itself if it is one already."""
    if isinstance(a, MaskedArray) and (dtype is None or np.dtype(dtype) == a.dtype) and (
            order in (None, "A", "K") or a.flags["C_CONTIGUOUS" if order == "C" else "F_CONTIGUOUS"]):
        return a
    return MaskedArray(a, dtype=dtype, copy=False, keep_mask=True, subok=True, order=order)


def _signature(text, f, name=None, doc=None):
    """Gives ``f`` the signature ``text``, the name ``name`` and a docstring."""
    scope = {"_NoValue": _NoValue, "float": float, "int": int}
    exec(f"def f{text}: pass", scope)  # noqa: S102  (the texts are written below)
    f.__signature__ = _inspect.signature(scope["f"])
    if name:
        f.__name__ = f.__qualname__ = name
    if doc:
        f.__doc__ = doc
    return f


def _wrap_new(name, signature):
    f = getattr(np, name)

    def g(*args, fill_value=None, hardmask=False, **kwargs):
        r = f(*args, **kwargs)
        r = _new(np.asarray(r), None, None) if type(r) is not tuple else tuple(masked_array(x) for x in r)
        if fill_value is not None:
            r.fill_value = fill_value
        if hardmask:
            r._hardmask = True
        return r
    return _signature(signature, g, name, f"``numers.{name}`` as a masked array, nothing masked.")


left_shift, right_shift, power = _shift("left_shift"), _shift("right_shift"), _power
power.__name__ = power.__qualname__ = "power"

_EXTRA = "fill_value=None, hardmask=False)"
arange = _wrap_new("arange", "(start_or_stop, /, stop=None, step=1, *, dtype=None, device=None, like=None, " + _EXTRA)
empty = _wrap_new("empty", "(shape, dtype=None, order='C', *, device=None, like=None, " + _EXTRA)
frombuffer = _wrap_new("frombuffer", "(buffer, dtype=None, count=-1, offset=0, *, like=None)")
fromfunction = _wrap_new("fromfunction", "(function, shape, *, dtype=float, like=None, **kwargs)")
identity = _wrap_new("identity", "(n, dtype=None, *, like=None, " + _EXTRA)
indices = _wrap_new("indices", "(dimensions, dtype=int, sparse=False, *, " + _EXTRA)
ones = _wrap_new("ones", "(shape, dtype=None, order='C', *, device=None, like=None, " + _EXTRA)
zeros = _wrap_new("zeros", "(shape, dtype=None, order='C', *, device=None, like=None, " + _EXTRA)


def _like(name, signature):
    f = getattr(np, name)
    return _signature(signature, lambda a, *args, **kwargs: asanyarray(f(a, *args, **kwargs)), name,
                      f"``numers.{name}`` with the mask of a masked array.")


empty_like = _like("empty_like", "(prototype, /, dtype=None, order='K', subok=True, shape=None, *, device=None)")
ones_like = _like("ones_like", "(a, dtype=None, order='K', subok=True, shape=None, *, device=None)")
zeros_like = _like("zeros_like", "(a, dtype=None, order='K', subok=True, shape=None, *, device=None)")


def fromflex(fxarray):
    """The masked array of an array with the fields ``_data`` and ``_mask`` (``MaskedArray.toflex``)."""
    return masked_array(fxarray["_data"], mask=fxarray["_mask"])


def fromfile(file, dtype=float, count=-1, sep=""):
    """Not implemented, as in NumPy."""
    raise NotImplementedError("fromfile() not yet implemented for a MaskedArray.")


# Masks ------------------------------------------------------------------------------------------------


def getmask(a):
    """The mask of ``a``, ``nomask`` if it has none."""
    return getattr(a, "_mask", nomask)


get_mask = getmask


def getmaskarray(arr):
    """The mask of ``arr`` as a full ``bool`` array."""
    m = getmask(arr)
    if m is nomask:
        d = getdata(arr)
        return make_mask_none(d.shape, d.dtype)
    return m


def getdata(a, subok=True):
    """The data of ``a`` as an array."""
    if isinstance(a, MaskedArray):
        return np.asarray(a._data) if isinstance(a, mvoid) else a._data
    return a if isinstance(a, np.Array) and subok else np.asarray(a)


get_data = getdata


def is_mask(m):
    """Whether ``m`` is a mask: a ``bool`` array."""
    return getattr(m, "dtype", None) == MaskType and not isinstance(m, type)


def is_masked(x):
    """Whether ``x`` has any masked element."""
    m = getmask(x)
    return False if m is nomask else _b.bool(np.any(flatten_mask(m)))


def isMaskedArray(x):
    """Whether ``x`` is a masked array."""
    return isinstance(x, MaskedArray)


isMA = isarray = isMaskedArray


def make_mask(m, copy=False, shrink=True, dtype=MaskType):
    """``m`` as a mask, or ``nomask`` if ``shrink`` and nothing is masked."""
    if m is nomask:
        return nomask
    dtype = make_mask_descr(dtype)
    if isinstance(m, MaskedArray):
        m = m.filled(True)
    if isinstance(m, np.Array) and m.dtype.names is not None and dtype == MaskType:
        return np.ones(m.shape, dtype=dtype)
    r = m if isinstance(m, np.Array) and m.dtype == dtype and not copy \
        else np.array(m, copy=True if copy else None, dtype=dtype)
    return _shrink_mask(r) if shrink else r


def make_mask_none(newshape, dtype=None):
    """A mask of ``newshape`` with nothing masked."""
    return np.zeros(newshape, dtype=MaskType if dtype is None else make_mask_descr(dtype))


def make_mask_descr(ndtype):
    """The dtype of a mask of ``ndtype``: ``bool`` for every element of every field."""
    d = np.dtype(ndtype)
    if d.names is None:
        return _BOOL
    m = _n._ma_mask_dtype(d)
    return d if m == d else m


_BOOL = np.dtype(bool)


def mask_or(m1, m2, copy=False, shrink=True):
    """``m1 | m2`` of two masks; ``nomask`` if both are, or with ``shrink`` if nothing is masked."""
    if m1 is nomask or m1 is False:
        return make_mask(m2, copy=copy, shrink=shrink, dtype=getattr(m2, "dtype", MaskType))
    if m2 is nomask or m2 is False:
        return make_mask(m1, copy=copy, shrink=shrink, dtype=getattr(m1, "dtype", MaskType))
    if m1 is m2 and is_mask(m1):
        return _shrink_mask(m1) if shrink else m1
    a, b = (getattr(m, "dtype", None) for m in (m1, m2))
    if a != b:
        raise ValueError(f"Incompatible dtypes '{a}'<>'{b}'")
    return _wm(_n._ma_mask_or(np.asarray(m1), np.asarray(m2), shrink))


def flatten_mask(mask):
    """The mask as a flat ``bool`` array, with an element for every field of a record."""
    m = np.asarray(mask)
    if m.dtype.names:
        return np.concatenate([flatten_mask(m[name]) for name in m.dtype.names])
    return m.astype(bool).ravel()


def _columns(a):
    """The single elements of records as a last axis, in the dtype they have in common."""
    from numers.lib.recfunctions import structured_to_unstructured
    return structured_to_unstructured(a)


def flatten_structured_array(a):
    """An array of records with the elements of all fields as a last axis."""
    if isinstance(a, MaskedArray):
        return _new(_columns(np.asarray(a._data)), _columns(getmaskarray(a)))
    return _columns(np.asarray(a))


# Fill values ------------------------------------------------------------------------------------------


def _dtype_of(obj):
    if isinstance(obj, np.dtype):
        return obj
    return obj.dtype if hasattr(obj, "dtype") else np.asarray(obj).dtype


def default_fill_value(obj):
    """The default fill value of the dtype of ``obj``: ``True``, ``999999``, ``1e20``, ``'N/A'``."""
    return _n._ma_fill_value("default", _dtype_of(obj))


def maximum_fill_value(obj):
    """The smallest value of the dtype, which ``max`` fills masked elements with."""
    return _n._ma_fill_value("max", _dtype_of(obj))


def minimum_fill_value(obj):
    """The largest value of the dtype, which ``min`` fills masked elements with."""
    return _n._ma_fill_value("min", _dtype_of(obj))


def _check_fill_value(fill_value, ndtype):
    return _n._ma_check_fill(fill_value, np.dtype(ndtype))


def get_fill_value(a):
    """The fill value of ``a``, the default one of its dtype if it is not a masked array."""
    return a.fill_value if isinstance(a, MaskedArray) else default_fill_value(a)


def set_fill_value(a, fill_value):
    """Sets the fill value of ``a`` if it is a masked array."""
    if isinstance(a, MaskedArray):
        a.set_fill_value(fill_value)


def common_fill_value(a, b):
    """The fill value of ``a`` and ``b`` if they have the same one, else ``None``."""
    t1, t2 = get_fill_value(a), get_fill_value(b)
    return t1 if t1 == t2 else None


def filled(a, fill_value=None):
    """``a`` with masked elements replaced by ``fill_value``, as an array."""
    if hasattr(a, "filled"):
        return a.filled(fill_value)
    return a if isinstance(a, np.Array) else np.asarray(a)


def fix_invalid(a, mask=nomask, copy=True, fill_value=None):
    """``a`` with NaN and infinite elements masked and replaced by the fill value."""
    a = masked_array(a, copy=copy, mask=mask, subok=True)
    fill = a._fill_value if fill_value is None else _fill(fill_value, a.dtype)
    d, m = _n._ma_fix_invalid(a._data, _rm(a._mask), fill)
    if m is None:
        return a
    a._data[...] = d
    return _new(a._data, m, a)


# Masking by value ------------------------------------------------------------------------------------


def masked_where(condition, a, copy=True):
    """``a`` masked where ``condition`` is true."""
    cond = make_mask(condition, shrink=False)
    x = MaskedArray(a, copy=copy)
    if x.dtype.names is None:
        r = _new(*_n._ma_masked_where(x._data, _rm(x._mask), cond), x)
    else:
        if cond.shape and cond.shape != x.shape:
            raise IndexError("Inconsistent shape between the condition and the input "
                             f"(got {cond.shape} and {x.shape})")
        r = _new(x._data, x._mask.copy(), x)
        r.mask = _n._ma_mask_or(x._mask, np.broadcast_to(cond, x.shape), False)
    if not copy and isinstance(a, MaskedArray) and r._mask is not nomask:
        if a._mask is nomask:
            a._mask = r._mask
        else:
            a._mask[...] = r._mask
    return r


def _by_value(cmp):
    def f(x, value, copy=True):
        return masked_where(cmp(x, value), x, copy)
    return f


masked_greater = _by_value(greater)
masked_greater_equal = _by_value(greater_equal)
masked_less = _by_value(less)
masked_less_equal = _by_value(less_equal)
masked_not_equal = _by_value(not_equal)
masked_greater.__doc__ = "``x`` masked where it is greater than ``value``."


def masked_equal(x, value, copy=True):
    """``x`` masked where it equals ``value``, which becomes the fill value."""
    r = masked_where(equal(x, value), x, copy)
    r.fill_value = value
    return r


def masked_object(x, value, copy=True, shrink=True):
    """``x`` masked where it equals ``value``, which becomes the fill value; a string array, say."""
    m = make_mask(np.asarray(getdata(x) == value), shrink=shrink)
    return masked_array(x, mask=mask_or(getmask(x), m, shrink=shrink), copy=copy, fill_value=value)


def masked_inside(x, v1, v2, copy=True):
    """``x`` masked where it lies in ``[v1, v2]``."""
    if v2 < v1:
        v1, v2 = v2, v1
    xf = filled(x)
    return masked_where(np.logical_and(xf >= v1, xf <= v2), x, copy)


def masked_outside(x, v1, v2, copy=True):
    """``x`` masked where it lies outside ``[v1, v2]``."""
    if v2 < v1:
        v1, v2 = v2, v1
    xf = filled(x)
    return masked_where(np.logical_or(xf < v1, xf > v2), x, copy)


def masked_invalid(a, copy=True):
    """``a`` masked where it is NaN or infinite."""
    r = masked_where(~np.isfinite(getdata(a)), a, copy)
    if r._mask is nomask:
        r._mask = make_mask_none(r.shape, r.dtype)
    return r


def masked_values(x, value, rtol=1e-5, atol=1e-8, copy=True, shrink=True):
    """``x`` masked where it is about ``value`` (equal for integers)."""
    d = filled(x, value)
    d = d.copy() if copy else d
    r = _new(*_n._ma_masked_where(d, None, None, np.asarray(value)[()], rtol, atol))
    r.fill_value = value
    if not shrink and r._mask is nomask:
        r._mask = make_mask_none(r.shape)
    return r


# Functions of the methods -----------------------------------------------------------------------------


def _method(name):
    method = getattr(MaskedArray, name)

    def f(a, *args, **kwargs):
        return getattr(asanyarray(a), name)(*args, **kwargs)
    params = list(_inspect.signature(method).parameters.values())
    params[0] = params[0].replace(name="a")
    f.__signature__ = _inspect.Signature(params)
    f.__name__ = f.__qualname__ = name
    f.__doc__ = f"``MaskedArray.{name}`` of ``a``.\n\n{method.__doc__}"
    return f


for _name in ("all", "any", "anom", "argmax", "argmin", "copy", "count", "cumprod", "cumsum", "diagonal",
              "harden_mask", "ids", "mean", "nonzero", "prod", "product", "ravel", "repeat", "shrink_mask",
              "soften_mask", "std", "sum", "swapaxes", "trace", "var"):
    globals()[_name] = _method(_name)
anomalies = anom
sometrue, alltrue = logical_or.reduce, logical_and.reduce


def compress(condition, a, axis=None, out=None):
    """The elements of ``a`` along ``axis`` where ``condition`` is true."""
    return asanyarray(a).compress(condition, axis, out)


def compressed(x):
    """The unmasked elements of ``x``, as a 1-d array."""
    return asanyarray(x).compressed()


def squeeze(a, axis=None, *, fill_value=None, hardmask=False):
    """``a`` without its axes of length 1."""
    r = asanyarray(a).squeeze(axis)
    if fill_value is not None:
        r.fill_value = fill_value
    if hardmask:
        r._hardmask = True
    return r


def min(obj, axis=None, out=None, fill_value=None, keepdims=_NoValue):
    """``MaskedArray.min`` of ``obj``."""
    return asanyarray(obj).min(axis, out, fill_value, keepdims)


def max(obj, axis=None, out=None, fill_value=None, keepdims=_NoValue):
    """``MaskedArray.max`` of ``obj``."""
    return asanyarray(obj).max(axis, out, fill_value, keepdims)


amin, amax = min, max


def minmax(obj, axis=None, out=None, fill_value=None, keepdims=_NoValue):
    """The minimum and the maximum of ``obj``; ``out`` is a pair of arrays."""
    if out is not None and (type(out) is not tuple or len(out) != 2):
        raise TypeError("'out' must be a tuple of two arrays")
    low, high = out or (None, None)
    return min(obj, axis, low, fill_value, keepdims), max(obj, axis, high, fill_value, keepdims)


def assert_array_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    """Raises ``AssertionError`` unless the masks are equal, and the data wherever it is not masked."""
    __tracebackhide__ = True
    import operator
    from numers.testing import assert_array_compare, build_err_msg
    actual, desired = asanyarray(actual), asanyarray(desired)
    header = "Arrays are not equal"

    def with_arrays(msg):
        for name, a in (("ACTUAL", actual), ("DESIRED", desired)) if verbose else ():
            lines = repr(a).splitlines()
            msg += f"\n {name}: " + ("\n".join(lines[:3]) + "..." if len(lines) > 4 else "\n".join(lines))
        return msg

    if actual.shape == desired.shape or (not strict and 0 in (actual.ndim, desired.ndim)):
        differ = getmaskarray(actual) != getmaskarray(desired)
        if differ.any():
            n = np.count_nonzero(differ)
            text = f"{err_msg}\nMismatched mask elements: {n} / {differ.size} ({100 * n / differ.size:.3g}%)"
            if differ.ndim > 0:
                at = np.argwhere(differ)
                text += ("\nMask mismatch at index:" if n == 1 else "\nMask mismatch at indices:" if n <= 5
                         else "\nFirst 5 mask mismatches are at indices:")
                for p in at[:5]:
                    a, d = (x if x.ndim == 0 else x[tuple(p)] for x in (actual, desired))
                    text += f"\n {p.tolist()}: {a!s} (ACTUAL), {d!s} (DESIRED)"
            raise AssertionError(with_arrays(build_err_msg([], text, header=header, verbose=False)))
    try:
        assert_array_compare(operator.__eq__, actual.filled(0), desired.filled(0), err_msg=err_msg, verbose=False,
                             header=header, strict=strict)
    except AssertionError as e:
        raise AssertionError(with_arrays(str(e))) from None


def ptp(obj, axis=None, out=None, fill_value=None, keepdims=_NoValue):
    """``MaskedArray.ptp`` of ``obj``."""
    return asanyarray(obj).ptp(axis, out, fill_value, keepdims)


def take(a, indices, axis=None, out=None, mode="raise"):
    return asanyarray(a).take(indices, axis, out, mode)


def transpose(a, axes=None):
    a = asanyarray(a)
    return a.transpose() if axes is None else a.transpose(axes)


def reshape(a, new_shape, order="C"):
    return asanyarray(a).reshape(new_shape, order=order)


def round(a, decimals=0, out=None):
    """``a`` rounded to ``decimals`` places."""
    return asanyarray(a).round(decimals, out)


around = round


def round_(a, decimals=0, out=None):
    """``round``, by its old name."""
    _warnings.warn("numpy.ma.round_ is deprecated. Use numpy.ma.round instead.", DeprecationWarning, stacklevel=2)
    return round(a, decimals, out)


def clip(a, a_min=None, a_max=None, out=None, *, min=None, max=None, fill_value=None, hardmask=False, **kwargs):
    """The elements of ``a`` limited to ``[a_min, a_max]``."""
    r = asanyarray(a).clip(a_min if min is None else min, a_max if max is None else max, out, **kwargs)
    if fill_value is not None:
        r.fill_value = fill_value
    if hardmask:
        r._hardmask = True
    return r


def shape(obj):
    return np.shape(getdata(obj))


def size(obj, axis=None):
    return np.size(getdata(obj), axis)


def ndim(obj):
    return np.ndim(getdata(obj))


def argsort(a, axis=_NoValue, kind=None, order=None, endwith=True, fill_value=None, *, stable=None,
            descending=None):
    """The indices that sort ``a``, masked elements last."""
    a = a if isinstance(a, np.Array) else np.asarray(a)
    if axis is _NoValue:
        axis = _argsort_axis(a)
    if isinstance(a, MaskedArray):
        return a.argsort(axis, kind, order, endwith, fill_value, stable=stable, descending=descending)
    return a.argsort(axis, kind, order, stable=stable, descending=descending)


def sort(a, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=None, descending=None):
    """A sorted copy of ``a``, masked elements last."""
    a = a.copy() if isinstance(a, np.Array) else np.array(a)
    if axis is None:
        a, axis = a.flatten(), 0
    if isinstance(a, MaskedArray):
        a.sort(axis, kind, order, endwith, fill_value, stable=stable, descending=descending)
    else:
        a.sort(axis, kind, order, stable=stable, descending=descending)
    return a


def resize(x, new_shape):
    """``x`` repeated to ``new_shape``, the mask with it."""
    m = getmask(x)
    return _out(np.asarray(np.resize(getdata(x), new_shape)), None if m is nomask else np.resize(m, new_shape),
                _new(getdata(x), None, None, type(x)) if isinstance(x, MaskedArray) and x is not masked else None)


def put(a, indices, values, mode="raise"):
    """Sets the flat ``indices`` of ``a`` to ``values``."""
    if not isinstance(a, MaskedArray):
        raise TypeError("put needs a masked array")
    a.put(indices, values, mode)


def putmask(a, mask, values):
    """Sets ``a`` to ``values`` (repeated) where ``mask``, with the mask of ``values``."""
    if not isinstance(a, MaskedArray):
        a = masked_array(a)
    cond = _pair(mask) if isinstance(mask, MaskedArray) else (np.asarray(mask, dtype=bool), None)
    a._mask = _wm(_n._ma_putmask(a._data, _rm(a._mask), a._hardmask, cond, _pair(values)))


def expand_dims(a, axis):
    """``a`` with a new axis of length 1 at ``axis``."""
    return asanyarray(a)._map(lambda d: np.expand_dims(d, axis))


def concatenate(arrays, axis=0):
    """The masked arrays joined along ``axis``."""
    return _join(arrays, "concatenate", axis)


def _join(arrays, mode, axis=0):
    d, m = _n._ma_join([(getdata(a), _rm(getmask(a))) for a in arrays], mode, axis)
    like = next((a for a in arrays if type(a) is not MaskedArray and isinstance(a, MaskedArray)), None)
    return _new(d, _rm(_shrink_mask(_wm(m))), None, _class_of(like))


def append(a, b, axis=None):
    """``b`` joined after ``a``; flat when ``axis`` is ``None``."""
    a, b = asanyarray(a), asanyarray(b)
    if axis is None:
        a, b, axis = a.ravel(), b.ravel(), 0
    return concatenate([a, b], axis)


def diag(v, k=0):
    """The ``k``-th diagonal of a 2-d ``v``, or a 2-d array with ``v`` on it."""
    v = asanyarray(v)
    return v._map(lambda a: np.diag(a, k))


def where(condition, x=None, y=None):
    """Elements of ``x`` where ``condition``, of ``y`` elsewhere; masked where the chosen one is, or where
    ``condition`` is."""
    if x is None and y is None:
        return nonzero(condition)
    if x is None or y is None:
        raise ValueError("Must provide both 'x' and 'y' or neither.")
    x, y = (None if v is masked else _pair(v) for v in (x, y))
    return _new(*_n._ma_where(_pair(condition), x, y))


def choose(indices, choices, out=None, mode="raise"):
    """``numpy.choose``, masked where the chosen element or the index is."""
    pairs = [None if x is masked else (filled(x), _rm(getmask(x))) for x in choices]
    d, m = _n._ma_choose(_pair(indices), pairs, mode)
    if out is not None:
        np.copyto(getdata(out), d, casting="unsafe")
        if isinstance(out, MaskedArray):
            out.__setmask__(_wm(m))
        return out
    return _new(d, m)


def dot(a, b, strict=False, out=None):
    """The product of ``a`` and ``b`` with masked elements as 0; masked where no pair of unmasked elements
    went into an element, or with ``strict`` where any masked one did."""
    if not isinstance(strict, _b.bool):  # NumPy's method takes ``out`` second
        strict, out = False, strict
    a, b = asanyarray(a), asanyarray(b)
    d, m = _n._ma_dot((a._data, _rm(a._mask)), (b._data, _rm(b._mask)), strict)
    if out is None:
        return _new(d, None if d.ndim == 0 and m is not None and not m else m, None, _class_of(a))
    np.copyto(getdata(out), d, casting="same_kind")
    if isinstance(out, MaskedArray):
        out._mask = np.zeros(d.shape, dtype=bool) if m is None else m
    return out


def inner(a, b):
    """The inner product with masked elements as 0."""
    return _out(np.asarray(np.inner(filled(a, 0), filled(b, 0))))


innerproduct = inner


def outer(a, b):
    """The outer product with masked elements as 0; masked where either element is."""
    d = np.outer(filled(a, 0), filled(b, 0))
    if getmask(a) is nomask and getmask(b) is nomask:
        return masked_array(d)
    m = np.logical_or(getmaskarray(a).ravel()[:, None], getmaskarray(b).ravel()[None, :])
    return masked_array(d, mask=_shrink_mask(m))


outerproduct = outer


def convolve(a, v, mode="full", propagate_mask=True):
    """The discrete convolution; masked where a masked element went into it (or, without
    ``propagate_mask``, where only masked ones did)."""
    return _new(*_n._ma_convolve(_pair(a), _pair(v), mode, False, propagate_mask))


def correlate(a, v, mode="valid", propagate_mask=True):
    """The cross-correlation, masked like ``convolve``."""
    return _new(*_n._ma_convolve(_pair(a), _pair(v), mode, True, propagate_mask))


def diff(a, /, n=1, axis=-1, prepend=_NoValue, append=_NoValue):
    """The ``n``-th differences along ``axis``, masked where an element that went in is."""
    if n == 0:
        return a
    if n < 0:
        raise ValueError(f"order must be non-negative but got {n!r}")
    a = asanyarray(a)
    first, last = (None if x is _NoValue else _pair(asanyarray(x)) for x in (prepend, append))
    like = a if first is None and last is None else None
    return _new(*_n._ma_diff(_pair(a), n, axis, first, last), like)


def allequal(a, b, fill_value=True):
    """Whether ``a`` and ``b`` are equal where neither is masked; masked elements count as equal when
    ``fill_value``."""
    m = mask_or(getmask(a), getmask(b))
    if m is not nomask and not fill_value:
        return False
    d = np.equal(getdata(a), getdata(b))
    return np.all(d if m is nomask else np.logical_or(d, m))


def allclose(a, b, masked_equal=True, rtol=1e-5, atol=1e-8):
    """Whether ``a`` and ``b`` are equal within a tolerance where neither is masked."""
    return _n._ma_allclose(_pair(masked_array(a)), _pair(masked_array(b)), masked_equal, rtol, atol)
