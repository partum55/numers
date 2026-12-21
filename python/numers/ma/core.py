# ruff: noqa: F821, F822
"""``numpy.ma.core`` on the Rust core: ``MaskedArray`` keeps a ``numers.Array`` of data and a ``bool``
``Array`` mask (or ``nomask``); ufuncs, reductions, indexing, sorting and joining run in ``numers::ma``."""

import builtins as _b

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
    return np.asarray(x), None


def _new(data, mask=None, like=None):
    """A ``MaskedArray`` of a data array and a mask from the Rust core, with the fill value and the hard
    mask of ``like``."""
    r = MaskedArray.__new__(MaskedArray)
    r._data, r._mask = data, _wm(mask)
    r._fill_value = like._fill_value if isinstance(like, MaskedArray) and like.dtype == data.dtype else None
    r._hardmask = like._hardmask if isinstance(like, MaskedArray) else False
    r._sharedmask = False
    return r


def _out(data, mask=None, like=None):
    """``_new``, but a 0-d result is a scalar, or ``masked``."""
    if data.ndim == 0:
        if mask is not None and _b.bool(mask):
            return masked
        return data[()]
    return _new(data, mask, like)


# Elementwise functions --------------------------------------------------------------------------------


_REDUCTIONS = {"add": "sum", "multiply": "prod", "maximum": "max", "minimum": "min", "logical_and": "all",
               "logical_or": "any"}


class _MaskedUfunc:
    """A masked ufunc: masked where an operand is, and where the ufunc is out of its domain."""

    def __init__(self, name, nin):
        self.__name__ = name
        self.nin = nin
        self.__doc__ = f"The masked ``{name}``."

    def __call__(self, *args, **kwargs):
        if len(args) != self.nin:
            raise TypeError(f"{self.__name__} takes {self.nin} arguments")
        like = next((a for a in args if isinstance(a, MaskedArray)), None)
        d, m = _n._ma_ufunc(self.__name__, *(_pair(a) for a in args))
        if not isinstance(like, MaskedArray) or like.ndim == 0:
            return _out(d, m, like)
        return _new(d, m, like)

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
        return self(a.reshape(a.shape + (1,) * b.ndim), b)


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


class _Extremum(_MaskedUfunc):
    """``maximum`` and ``minimum``: of two arrays elementwise, or of one along ``axis``."""

    def __call__(self, a, b=None, **kwargs):
        if b is None:
            return _reduce("max" if self.__name__ == "maximum" else "min", asanyarray(a), None)
        return _MaskedUfunc.__call__(self, a, b)

    def reduce(self, target, axis=None):
        """The extremum along ``axis``; of all elements by default, as in NumPy."""
        return _MaskedUfunc.reduce(self, target, axis)


maximum = _Extremum("maximum", 2)
minimum = _Extremum("minimum", 2)


def _compare(name, a, b):
    """``==`` and ``!=``: where both are masked they are equal."""
    d, m = _n._ma_ufunc(name, _pair(a), _pair(b), compare=True)
    return _out(d, m) if d.ndim == 0 else _new(d, m)


def angle(z, deg=False):
    """The angle of complex numbers, masked where ``z`` is."""
    return _apply_data(lambda d: np.angle(d, deg), z)


def _apply_data(f, x):
    """``f`` of the data of ``x``, with the mask of ``x``."""
    x = asanyarray(x)
    return _out(np.asarray(f(x._data)), _rm(x._mask), x)


# Reductions -------------------------------------------------------------------------------------------


def _reduce(kind, x, axis=None, dtype=None, keepdims=False, ddof=0):
    d, m = _n._ma_reduce(kind, x._data, _rm(x._mask), axis, keepdims, ddof, dtype)
    if kind in ("argmin", "argmax"):
        return d[()] if d.ndim == 0 else d
    return _out(d, m, x)


def _no_out(out):
    if out is not None:
        raise NotImplementedError("numers.ma reductions do not take out=")


# The masked array -------------------------------------------------------------------------------------


def _scan(seq):
    """Lists holding masked values: their data (``0`` where masked) and mask, or ``None``."""
    found = False

    def walk(x):
        nonlocal found
        if isinstance(x, (list, tuple)):
            parts = [walk(e) for e in x]
            return [p[0] for p in parts], [p[1] for p in parts]
        if isinstance(x, MaskedArray):
            found = True
            return x.filled(0).tolist() if x.ndim else (float("nan") if x is masked else x._data[()]), \
                getmaskarray(x).tolist() if x.ndim else _b.bool(getmaskarray(x))
        return x, False

    data, mask = walk(seq)
    return (data, mask) if found else None


class MaskedArray:
    """An array with a mask: ``True`` in the mask marks an element as missing (invalid)."""

    __array_ufunc__ = None
    __array_priority__ = 15

    @staticmethod
    def __numers_ufunc__(name, args, kwargs):
        """A ``numers`` ufunc called with a masked array: the masked ufunc of the same name, its
        result written to ``out`` if one is given."""
        out = kwargs.pop("out", None)
        if isinstance(out, tuple) and len(out) == 1:
            out = out[0]
        if kwargs or len(args) not in (1, 2):
            return NotImplemented
        r = asanyarray(_ufunc(name, len(args))(*args))
        if out is None:
            return r
        if isinstance(out, MaskedArray):
            out._data[...] = r._data
            out._mask = nomask if r._mask is nomask else r._mask.copy()
        else:
            out[...] = r._data
        return out

    def __init__(self, data=None, mask=nomask, dtype=None, copy=False, subok=True, ndmin=0, fill_value=None,
                 keep_mask=True, hard_mask=None, shrink=True, order=None):
        old_mask, old_fill, old_hard = nomask, None, False
        if isinstance(data, MaskedArray):
            old_mask, old_fill, old_hard = data._mask, data._fill_value, data._hardmask
            data = data._data
        elif isinstance(data, (list, tuple)):
            scanned = _scan(data)
            if scanned is not None:
                data, old_mask = scanned
                old_mask = np.array(old_mask, dtype=bool)
        d = np.array(data, dtype=dtype, copy=True if copy else None, order=order or "K", ndmin=ndmin)
        if not keep_mask:
            old_mask = nomask
        if mask is masked or (mask is not nomask and mask is not None):
            new_mask = np.array(True if mask is masked else mask, dtype=bool)
            if old_mask is not nomask:
                new_mask = np.logical_or(old_mask.reshape(d.shape), new_mask)
        else:
            new_mask = old_mask.copy() if copy and old_mask is not nomask else old_mask
        if new_mask is not nomask and old_mask is not nomask and old_mask.ndim and old_mask.shape != d.shape:
            new_mask = new_mask.reshape(d.shape)
        try:
            d, m = _n._ma_new(d, _rm(new_mask))
        except ValueError as e:
            if str(e).startswith("Mask and data not compatible"):
                raise MaskError(str(e)) from None
            raise
        self._data, self._mask = d, _wm(m)
        if self._mask is not nomask and self._mask is new_mask is old_mask:
            self._sharedmask = True
        else:
            self._sharedmask = False
        self._hardmask = old_hard if hard_mask is None else _b.bool(hard_mask)
        self._fill_value = None
        self.fill_value = fill_value if fill_value is not None else old_fill

    # Attributes

    @property
    def data(self):
        """The data, masked elements included."""
        return self._data

    @property
    def mask(self):
        """The mask: ``True`` where an element is masked, or ``nomask``."""
        return self._mask

    @mask.setter
    def mask(self, value):
        self.__setmask__(value)

    def __setmask__(self, mask, copy=False):
        if mask is masked:
            mask = True
        if mask is nomask:
            if self._mask is not nomask and not self._hardmask:
                self._mask[...] = False
            return
        m = np.broadcast_to(np.asarray(mask, dtype=bool), self.shape)
        if self._mask is nomask:
            self._mask = np.array(m, dtype=bool)
        elif self._hardmask:
            self._mask[...] = np.logical_or(self._mask, m)
        else:
            self._mask[...] = m

    @property
    def recordmask(self):
        """The mask; the same for arrays that are not structured."""
        return self._mask

    @property
    def baseclass(self):
        return np.Array

    @property
    def sharedmask(self):
        return self._sharedmask

    @property
    def hardmask(self):
        """Whether the mask is hard: assigning to masked elements does not unmask them."""
        return self._hardmask

    def harden_mask(self):
        self._hardmask = True
        return self

    def soften_mask(self):
        self._hardmask = False
        return self

    def unshare_mask(self):
        if self._sharedmask and self._mask is not nomask:
            self._mask = self._mask.copy()
            self._sharedmask = False
        return self

    def shrink_mask(self):
        """Makes the mask ``nomask`` if nothing is masked."""
        if self._mask is not nomask and not self._mask.any():
            self._mask = nomask
        return self

    @property
    def fill_value(self):
        """The value ``filled`` puts in place of masked elements."""
        if self._fill_value is None:
            return _n._ma_fill_value("default", self.dtype)
        return self._fill_value

    @fill_value.setter
    def fill_value(self, value):
        if value is None:
            self._fill_value = None
        elif isinstance(value, str) and self.dtype.kind not in "US":
            raise TypeError(f"Cannot set fill value of string with array of dtype {self.dtype}")
        else:
            try:
                self._fill_value = np.asarray(value, dtype=self.dtype)[()]
            except (OverflowError, ValueError):
                raise TypeError(f"Cannot convert fill_value {value!r} to dtype {self.dtype}") from None

    def get_fill_value(self):
        return self.fill_value

    def set_fill_value(self, value=None):
        self.fill_value = value

    shape = property(lambda self: self._data.shape)
    ndim = property(lambda self: self._data.ndim)
    size = property(lambda self: self._data.size)
    dtype = property(lambda self: self._data.dtype)
    itemsize = property(lambda self: self._data.itemsize)
    nbytes = property(lambda self: self._data.nbytes)
    strides = property(lambda self: self._data.strides)
    flags = property(lambda self: self._data.flags)
    base = property(lambda self: self._data.base)

    @property
    def T(self):
        return self.transpose()

    @property
    def mT(self):
        return self.swapaxes(-1, -2)

    @property
    def real(self):
        return _new(self._data.real, _rm(self._mask), None)

    @property
    def imag(self):
        return _new(self._data.imag, _rm(self._mask), None)

    @property
    def flat(self):
        return iter(self.ravel())

    def ids(self):
        """The ``id`` of the data and of the mask."""
        return id(self._data), id(self._mask)

    def iscontiguous(self):
        return self._data.flags["C_CONTIGUOUS"]

    # Conversions

    def filled(self, fill_value=None):
        """The data with masked elements replaced by ``fill_value``, or the fill value."""
        if fill_value is None and self._fill_value is not None:
            fill_value = self._fill_value
        return _n._ma_filled(self._data, _rm(self._mask), fill_value)

    def compressed(self):
        """The unmasked elements, as a 1-d array."""
        return _n._ma_compressed(self._data, _rm(self._mask))

    def count(self, axis=None, keepdims=False):
        """How many elements are not masked along ``axis``."""
        r = _n._ma_count(self._data, _rm(self._mask), axis, keepdims)
        return r

    def tolist(self, fill_value=None):
        """Nested lists of the elements, ``None`` where masked."""
        if fill_value is not None:
            return self.filled(fill_value).tolist()
        data = self._data.tolist()
        if self._mask is nomask:
            return data
        return _mask_list(data, self._mask.tolist())

    def __array__(self, dtype=None, copy=None):
        return self._data if dtype is None else self._data.astype(dtype)

    def __bool__(self):
        return _b.bool(self._data)

    def __int__(self):
        if self._mask is not nomask and self._mask.any():
            raise MaskError("Cannot convert masked element to a Python int.")
        return int(self._data)

    def __float__(self):
        if self._mask is not nomask and self._mask.any():
            import warnings
            warnings.warn("Warning: converting a masked element to nan.", UserWarning, stacklevel=2)
            return float("nan")
        return float(self._data)

    def __complex__(self):
        return complex(self._data)

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __hash__(self):
        raise TypeError("unhashable type: 'MaskedArray'")

    # Indexing

    def __getitem__(self, key):
        key = _key(key)
        d, m, item = _n._ma_getitem(self._data, _rm(self._mask), key)
        if item:
            return masked if m is not None and _b.bool(m) else d[()]
        return _new(d, m, self)

    def __setitem__(self, key, value):
        masked_key = isinstance(key, MaskedArray) and not isinstance(value, MaskedArray)
        key = _key(key)
        if value is masked:
            vd, vm = None, None
        elif isinstance(value, MaskedArray):
            vd, vm = value._data, _rm(value._mask)
        else:
            vd, vm = value, None
        m = _n._ma_setitem(self._data, _rm(self._mask), key, vd, vm, self._hardmask, masked_key)
        self._mask = _wm(m)

    def put(self, indices, values, mode="raise"):
        """Sets the flat ``indices`` to ``values``, with their mask."""
        values = asanyarray(values)
        if self._hardmask and self._mask is not nomask:
            keep = np.asarray(indices).ravel()
            free = ~self._mask.ravel()[keep]
            indices, values = keep[free], values.ravel()[free] if values.size > 1 else values
        self._data.put(indices, values._data, mode=mode)
        if self._mask is nomask and values._mask is nomask:
            return
        if self._mask is nomask:
            self._mask = np.zeros(self.shape, dtype=bool)
        self._mask.put(indices, getmaskarray(values), mode=mode)

    # Shape

    def _map(self, f):
        return _new(f(self._data), None if self._mask is nomask else f(self._mask), self)

    def reshape(self, *s, order="C"):
        return self._map(lambda a: a.reshape(*s, order=order))

    def ravel(self, order="C"):
        return self._map(lambda a: a.ravel(order))

    def flatten(self, order="C"):
        return self._map(lambda a: a.flatten(order))

    def transpose(self, *axes):
        return self._map(lambda a: a.transpose(*axes))

    def swapaxes(self, axis1, axis2):
        return self._map(lambda a: a.swapaxes(axis1, axis2))

    def squeeze(self, axis=None):
        return self._map(lambda a: a.squeeze(axis))

    def repeat(self, repeats, axis=None):
        return self._map(lambda a: a.repeat(repeats, axis))

    def take(self, indices, axis=None, out=None, mode="raise"):
        _no_out(out)
        return self._map(lambda a: np.take(a, getdata(indices), axis=axis, mode=mode))

    def diagonal(self, offset=0, axis1=0, axis2=1):
        return self._map(lambda a: a.diagonal(offset, axis1, axis2))

    def compress(self, condition, axis=None, out=None):
        _no_out(out)
        cond = getdata(condition)
        return self._map(lambda a: np.compress(cond, a, axis))

    def copy(self, order="C"):
        r = self._map(lambda a: a.copy(order))
        r._fill_value = self._fill_value
        return r

    __copy__ = copy

    def __deepcopy__(self, memo=None):
        return self.copy()

    def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
        r = _new(self._data.astype(dtype, order=order, casting=casting), _rm(self._mask), None)
        if self._mask is not nomask:
            r._mask = self._mask.copy()
        return r

    def view(self, dtype=None, type=None):
        if np.Array in (type, dtype):
            return self._data.view()
        if dtype is None or dtype is MaskedArray:
            return _new(self._data, _rm(self._mask), self)
        return _new(self._data.view(dtype), _rm(self._mask) if np.dtype(dtype).itemsize == self.itemsize else None)

    def resize(self, newshape, refcheck=True, order=False):
        raise ValueError("A masked array does not own its data and therefore cannot be resized.\n"
                         "Use the numpy.ma.resize function instead.")

    # Arithmetic

    def __add__(self, o): return add(self, o)
    def __radd__(self, o): return add(o, self)
    def __sub__(self, o): return subtract(self, o)
    def __rsub__(self, o): return subtract(o, self)
    def __mul__(self, o): return multiply(self, o)
    def __rmul__(self, o): return multiply(o, self)
    def __truediv__(self, o): return true_divide(self, o)
    def __rtruediv__(self, o): return true_divide(o, self)
    def __floordiv__(self, o): return floor_divide(self, o)
    def __rfloordiv__(self, o): return floor_divide(o, self)
    def __mod__(self, o): return remainder(self, o)
    def __rmod__(self, o): return remainder(o, self)
    def __pow__(self, o): return power(self, o)
    def __rpow__(self, o): return power(o, self)
    def __and__(self, o): return bitwise_and(self, o)
    def __rand__(self, o): return bitwise_and(o, self)
    def __or__(self, o): return bitwise_or(self, o)
    def __ror__(self, o): return bitwise_or(o, self)
    def __xor__(self, o): return bitwise_xor(self, o)
    def __rxor__(self, o): return bitwise_xor(o, self)
    def __lshift__(self, o): return left_shift(self, o)
    def __rshift__(self, o): return right_shift(self, o)
    def __matmul__(self, o): return dot(self, o)
    def __rmatmul__(self, o): return dot(o, self)
    def __divmod__(self, o): return floor_divide(self, o), remainder(self, o)
    def __neg__(self): return negative(self)
    def __pos__(self): return self.copy()
    def __abs__(self): return absolute(self)
    def __invert__(self): return _ufunc("invert", 1)(self)
    def __eq__(self, o): return _compare("equal", self, o)
    def __ne__(self, o): return _compare("not_equal", self, o)
    def __lt__(self, o): return _compare("less", self, o)
    def __le__(self, o): return _compare("less_equal", self, o)
    def __gt__(self, o): return _compare("greater", self, o)
    def __ge__(self, o): return _compare("greater_equal", self, o)

    def _inplace(self, f, o):
        self._mask = _wm(_n._ma_inplace(f.__name__, self._data, _rm(self._mask), _pair(o)))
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

    # Reductions

    def sum(self, axis=None, dtype=None, out=None, keepdims=False):
        _no_out(out)
        return _reduce("sum", self, axis, dtype, keepdims)

    def prod(self, axis=None, dtype=None, out=None, keepdims=False):
        _no_out(out)
        return _reduce("prod", self, axis, dtype, keepdims)

    product = prod

    def mean(self, axis=None, dtype=None, out=None, keepdims=False):
        _no_out(out)
        return _reduce("mean", self, axis, dtype, keepdims)

    def var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, mean=None, correction=None):
        _no_out(out)
        return _reduce("var", self, axis, dtype, keepdims, correction if correction is not None else ddof)

    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, mean=None, correction=None):
        _no_out(out)
        return _reduce("std", self, axis, dtype, keepdims, correction if correction is not None else ddof)

    def _extreme(self, kind, axis, fill_value, keepdims):
        x = self if fill_value is None else _new(self.filled(fill_value), None, self)
        return _reduce(kind, x, axis, keepdims=keepdims)

    def min(self, axis=None, out=None, fill_value=None, keepdims=False):
        _no_out(out)
        return self._extreme("min", axis, fill_value, keepdims)

    def max(self, axis=None, out=None, fill_value=None, keepdims=False):
        _no_out(out)
        return self._extreme("max", axis, fill_value, keepdims)

    def argmin(self, axis=None, fill_value=None, out=None, *, keepdims=False):
        _no_out(out)
        return self._extreme("argmin", axis, fill_value, keepdims)

    def argmax(self, axis=None, fill_value=None, out=None, *, keepdims=False):
        _no_out(out)
        return self._extreme("argmax", axis, fill_value, keepdims)

    def ptp(self, axis=None, out=None, fill_value=None, keepdims=False):
        _no_out(out)
        return self.max(axis, None, fill_value, keepdims) - self.min(axis, None, fill_value, keepdims)

    def all(self, axis=None, out=None, keepdims=False):
        _no_out(out)
        return _reduce("all", self, axis, keepdims=keepdims)

    def any(self, axis=None, out=None, keepdims=False):
        _no_out(out)
        return _reduce("any", self, axis, keepdims=keepdims)

    def cumsum(self, axis=None, dtype=None, out=None):
        _no_out(out)
        x = self if dtype is None else self.astype(dtype)
        return _new(*_n._ma_cumulate(x._data, _rm(x._mask), axis, False), self)

    def cumprod(self, axis=None, dtype=None, out=None):
        _no_out(out)
        x = self if dtype is None else self.astype(dtype)
        return _new(*_n._ma_cumulate(x._data, _rm(x._mask), axis, True), self)

    def anom(self, axis=None, dtype=None):
        """The deviations from the mean along ``axis``."""
        m = self.mean(axis, dtype)
        if axis is None or m is masked:
            return self - m
        return self - expand_dims(m, axis)

    anomalies = anom

    def trace(self, offset=0, axis1=0, axis2=1, dtype=None, out=None):
        _no_out(out)
        return self.diagonal(offset, axis1, axis2).sum(axis=-1, dtype=dtype)

    def dot(self, b, out=None, strict=False):
        _no_out(out)
        return dot(self, b, strict)

    def nonzero(self):
        """The indices of the unmasked elements that are not zero."""
        return np.nonzero(self.filled(0))

    def clip(self, min=None, max=None, out=None, **kwargs):
        _no_out(out)
        return _new(np.clip(self._data, getdata(min) if min is not None else None,
                            getdata(max) if max is not None else None),
                    None if self._mask is nomask else self._mask.copy(), self)

    def round(self, decimals=0, out=None):
        _no_out(out)
        return _apply_data(lambda d: np.round(d, decimals), self)

    def conj(self):
        return conjugate(self)

    conjugate = conj

    def argsort(self, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=None):
        """The indices that sort the array along ``axis``, masked elements last (first without ``endwith``)."""
        if stable:
            kind = "stable"
        return _n._ma_argsort(self._data, _rm(self._mask), axis, kind, endwith, fill_value)

    def sort(self, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=None):
        """Sorts in place, masked elements last (first without ``endwith``)."""
        if stable:
            kind = "stable"
        d, m = _n._ma_sort(self._data, _rm(self._mask), axis, kind, endwith, fill_value)
        if axis is None:
            d, m = d.reshape(self.shape), None if m is None else m.reshape(self.shape)
        self._data[...] = d
        if m is not None:
            self._mask[...] = m

    def torecords(self):
        raise NotImplementedError("numers.ma: structured masked arrays are not supported yet")

    toflex = torecords

    # Printing

    def __str__(self):
        return _format(self, " ")

    def __repr__(self):
        name = "masked_array"
        data = _format(self, ", ", len(name) + 6 if self.ndim <= 1 else 7)
        mask = "False" if self._mask is nomask else np.array2string(self._mask, separator=", ")
        fv = self.fill_value
        fv = repr(str(fv)) if self.dtype.kind in "US" else str(fv)
        default = self.dtype in (np.dtype(np.int64), np.dtype(np.float64), np.dtype(bool))
        ds = str(self.dtype)
        ds = ds if ds.isalnum() else repr(ds)
        if self.ndim <= 1 and self.size:
            ind = " " * (len(name) + 1)
            lines = [f"{name}(data={data},", f"{ind}mask={_indent(mask, len(ind) + 5)},",
                     f"{' ' * (len(ind) - 6)}fill_value={fv}"]
            if not default or self.size == 0:
                lines[-1] += ","
                lines.append(f"{' ' * (len(ind) - 1)}dtype={ds})")
            else:
                lines[-1] += ")"
            return "\n".join(lines)
        lines = [f"{name}(", f"  data={data},", f"  mask={_indent(mask, 7)},", f"  fill_value={fv}"]
        if not default or self.size == 0:
            lines[-1] += ","
            lines.append(f"  dtype={ds})")
        else:
            lines[-1] += ")"
        return "\n".join(lines)


def _key(key):
    """An index key with the data of masked arrays in it."""
    if isinstance(key, MaskedArray):
        return key._data
    if isinstance(key, tuple):
        return tuple(k._data if isinstance(k, MaskedArray) else k for k in key)
    return key


def _mask_list(data, mask):
    if isinstance(data, list):
        return [_mask_list(d, m) for d, m in zip(data, mask)]
    return None if mask else data


def _indent(text, n):
    return text.replace("\n", "\n" + " " * n)


def _format(x, sep, indent=0):
    """The elements of ``x`` with ``--`` for masked ones, as NumPy prints masked arrays."""
    if x._mask is nomask or (x.ndim == 0 and not x._mask.any()):
        s = np.array2string(x._data, separator=sep)
        return _indent(s, indent)
    if x.ndim == 0:
        return str(masked_print_option)
    opts = np.get_printoptions()
    edge = opts["edgeitems"] if x.size > opts["threshold"] else None
    cut = [edge if edge is not None and n > 2 * edge else None for n in x.shape]
    d, m = x._data, x._mask
    for ax, c in enumerate(cut):
        if c is not None:
            keep = list(range(c)) + list(range(x.shape[ax] - c, x.shape[ax]))
            d, m = d.take(keep, axis=ax), m.take(keep, axis=ax)
    data, mask = d.tolist(), m.tolist()
    show = repr if x.dtype.kind in "US" else str

    def rows(d, m, depth):
        if not isinstance(d, list):
            return str(masked_print_option) if m else show(d)
        inner = [rows(e, k, depth + 1) for e, k in zip(d, m)]
        if cut[depth] is not None:
            inner.insert(cut[depth], "...")
        if depth == x.ndim - 1:
            return "[" + sep.join(inner) + "]"
        glue = sep.rstrip() + "\n" * (x.ndim - 1 - depth) + " " * (depth + 1)
        return "[" + glue.join(inner) + "]"

    return _indent(rows(data, mask, 0), indent)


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


class MaskedConstant(MaskedArray):
    """``masked``: the one masked element, which every masked scalar result is."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            self = object.__new__(cls)
            self._data, self._mask = np.array(0.0), np.array(True)
            self._fill_value, self._hardmask, self._sharedmask = None, True, False
            cls._instance = self
        return cls._instance

    def __init__(self):
        pass

    def __str__(self):
        return str(masked_print_option)

    def __repr__(self):
        return "masked"

    def __format__(self, spec):
        return format(str(self), spec)

    def __bool__(self):
        return False

    def __setitem__(self, key, value):
        raise ValueError("assignment destination is read-only")

    def copy(self, *args, **kwargs):
        return self

    def __reduce__(self):
        return MaskedConstant, ()


masked = masked_singleton = MaskedConstant()


class mvoid(MaskedArray):
    """A masked element of a structured array."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("numers.ma: structured masked arrays are not supported yet")


# Construction -----------------------------------------------------------------------------------------


def masked_array(data=None, mask=nomask, dtype=None, copy=False, subok=True, ndmin=0, fill_value=None,
                 keep_mask=True, hard_mask=False, shrink=True, order=None):
    """A masked array of ``data`` with ``mask``."""
    return MaskedArray(data, mask, dtype, copy, subok, ndmin, fill_value, keep_mask, hard_mask, shrink, order)


def array(data, dtype=None, copy=False, order=None, mask=nomask, fill_value=None, keep_mask=True,
          hard_mask=False, shrink=True, subok=True, ndmin=0):
    """A masked array of ``data`` with ``mask``."""
    return MaskedArray(data, mask, dtype, copy, subok, ndmin, fill_value, keep_mask, hard_mask, shrink, order)


def asarray(a, dtype=None, order=None):
    """``a`` as a masked array, without copying where it can."""
    if isinstance(a, MaskedArray) and (dtype is None or np.dtype(dtype) == a.dtype):
        return a
    return masked_array(a, dtype=dtype, copy=False, keep_mask=True, order=order)


asanyarray = asarray


def _wrap_new(f):
    def g(*args, fill_value=None, hardmask=False, **kwargs):
        r = masked_array(f(*args, **kwargs), fill_value=fill_value, hard_mask=hardmask)
        return r
    g.__name__ = f.__name__
    g.__doc__ = f"``numers.{f.__name__}`` as a masked array, nothing masked."
    return g


arange = _wrap_new(np.arange)
empty = _wrap_new(np.empty)
frombuffer = _wrap_new(np.frombuffer)
fromfunction = _wrap_new(np.fromfunction)
identity = _wrap_new(np.identity)
indices = _wrap_new(np.indices)
ones = _wrap_new(np.ones)
zeros = _wrap_new(np.zeros)


def _like(f):
    def g(a, *args, **kwargs):
        m = getmask(a)
        r = masked_array(f(getdata(a), *args, **kwargs))
        if m is not nomask and r.shape == m.shape:
            r._mask = m.copy()
        return r
    g.__name__ = f.__name__
    return g


empty_like = _like(np.empty_like)
ones_like = _like(np.ones_like)
zeros_like = _like(np.zeros_like)


def fromflex(fxarray):
    raise NotImplementedError("numers.ma: structured masked arrays are not supported yet")


# Masks ------------------------------------------------------------------------------------------------


def getmask(a):
    """The mask of ``a``, ``nomask`` if it has none."""
    return getattr(a, "_mask", nomask)


get_mask = getmask


def getmaskarray(arr):
    """The mask of ``arr`` as a full ``bool`` array."""
    m = getmask(arr)
    if m is nomask:
        return np.zeros(np.shape(getdata(arr)), dtype=bool)
    return m


def getdata(a, subok=True):
    """The data of ``a`` as an array."""
    if isinstance(a, MaskedArray):
        return a._data
    return np.asarray(a)


get_data = getdata


def is_mask(m):
    """Whether ``m`` is a mask: a ``bool`` array."""
    return isinstance(m, np.Array) and m.dtype == np.dtype(bool)


def is_masked(x):
    """Whether ``x`` has any masked element."""
    m = getmask(x)
    if m is nomask:
        return False
    return _b.bool(m.any())


def isMaskedArray(x):
    """Whether ``x`` is a masked array."""
    return isinstance(x, MaskedArray)


isMA = isarray = isMaskedArray


def make_mask(m, copy=False, shrink=True, dtype=MaskType):
    """``m`` as a mask, or ``nomask`` if ``shrink`` and nothing is masked."""
    if m is nomask:
        return nomask
    if isinstance(m, MaskedArray):
        m = m.filled(True)
    return _wm(_n._ma_mask_or(np.asarray(m), None, shrink))


def make_mask_none(newshape, dtype=None):
    """A mask of ``newshape`` with nothing masked."""
    return np.zeros(newshape, dtype=bool)


def make_mask_descr(ndtype):
    """The dtype of a mask of ``ndtype``: ``bool`` for arrays that are not structured."""
    if np.dtype(ndtype).names:
        raise NotImplementedError("numers.ma: structured masked arrays are not supported yet")
    return np.dtype(bool)


def mask_or(m1, m2, copy=False, shrink=True):
    """``m1 | m2`` of two masks; ``nomask`` if both are, or with ``shrink`` if nothing is masked."""
    if m1 is nomask or m1 is False:
        return make_mask(m2, copy=copy, shrink=shrink)
    if m2 is nomask or m2 is False:
        return make_mask(m1, copy=copy, shrink=shrink)
    return _wm(_n._ma_mask_or(np.asarray(m1), np.asarray(m2), shrink))


def flatten_mask(mask):
    """The mask as a flat ``bool`` array; the same for arrays that are not structured."""
    return np.asarray(mask, dtype=bool).ravel() if np.ndim(mask) else np.asarray(mask, dtype=bool)


def flatten_structured_array(a):
    """``a`` itself for arrays that are not structured."""
    if getdata(a).dtype.names:
        raise NotImplementedError("numers.ma: structured masked arrays are not supported yet")
    return a


def harden_mask(a):
    return a.harden_mask()


def soften_mask(a):
    return a.soften_mask()


def ids(a):
    return a.ids()


# Fill values ------------------------------------------------------------------------------------------


def _dtype_of(obj):
    if isinstance(obj, (np.dtype, type)):
        return np.dtype(obj)
    if isinstance(obj, str):
        return np.dtype(obj)
    if isinstance(obj, (int, float, complex)) or obj is None:
        return np.asarray(obj if obj is not None else 0.0).dtype
    return getdata(obj).dtype


def default_fill_value(obj):
    """The default fill value of the dtype of ``obj``: ``True``, ``999999``, ``1e20``, ``'N/A'``."""
    return _n._ma_fill_value("default", _dtype_of(obj))


def maximum_fill_value(obj):
    """The smallest value of the dtype, which ``max`` fills masked elements with."""
    return _n._ma_fill_value("max", _dtype_of(obj))


def minimum_fill_value(obj):
    """The largest value of the dtype, which ``min`` fills masked elements with."""
    return _n._ma_fill_value("min", _dtype_of(obj))


def set_fill_value(a, fill_value):
    """Sets the fill value of ``a`` if it is a masked array."""
    if isinstance(a, MaskedArray):
        a.set_fill_value(fill_value)


def common_fill_value(a, b):
    """The fill value of ``a`` and ``b`` if they have the same one, else ``None``."""
    t1, t2 = getattr(a, "fill_value", None), getattr(b, "fill_value", None)
    return t1 if t1 is not None and t1 == t2 else None


def filled(a, fill_value=None):
    """``a`` with masked elements replaced by ``fill_value``, as an array."""
    if isinstance(a, MaskedArray):
        return a.filled(fill_value)
    return np.asarray(a)


def fix_invalid(a, mask=nomask, copy=True, fill_value=None):
    """``a`` with NaN and infinite elements masked and replaced by the fill value."""
    a = masked_array(a, copy=copy, mask=mask)
    if fill_value is None:
        fill_value = a._fill_value
    d, m = _n._ma_fix_invalid(a._data, _rm(a._mask), fill_value)
    return _new(d, m, a)


# Masking by value ------------------------------------------------------------------------------------


def masked_where(condition, a, copy=True):
    """``a`` masked where ``condition`` is true."""
    if isinstance(condition, MaskedArray):
        condition = condition.filled(True)
    a = masked_array(a, copy=copy) if copy or not isinstance(a, MaskedArray) else a
    d, m = _n._ma_masked_where(a._data, _rm(a._mask), np.asarray(condition))
    r = _new(d, m, a)
    if not copy and isinstance(a, MaskedArray) and m is not None:
        a._mask = r._mask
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


masked_object = masked_equal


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
    a = masked_array(a, copy=copy)
    return _new(*_n._ma_masked_where(a._data, _rm(a._mask)), a)


def masked_values(x, value, rtol=1e-5, atol=1e-8, copy=True, shrink=True):
    """``x`` masked where it is about ``value`` (equal for integers)."""
    x = masked_array(x, copy=copy)
    r = _new(*_n._ma_masked_where(x._data, _rm(x._mask), None, value, rtol, atol), x)
    r.fill_value = value
    if not shrink and r._mask is nomask:
        r._mask = np.zeros(r.shape, dtype=bool)
    return r


# Functions of the methods -----------------------------------------------------------------------------


def _method(name):
    def f(a, *args, **kwargs):
        return getattr(asanyarray(a), name)(*args, **kwargs)
    f.__name__ = name
    f.__doc__ = f"``MaskedArray.{name}`` of ``a``."
    return f


for _name in ("all", "any", "anom", "argmax", "argmin", "compress", "compressed", "copy", "count", "cumprod",
              "cumsum", "diagonal", "mean", "nonzero", "prod", "product", "ravel", "repeat", "std", "sum",
              "swapaxes", "trace", "var", "squeeze"):
    globals()[_name] = _method(_name)
anomalies = anom
alltrue = all
sometrue = any


def min(obj, axis=None, out=None, fill_value=None, keepdims=False):
    return asanyarray(obj).min(axis, out, fill_value, keepdims)


def max(obj, axis=None, out=None, fill_value=None, keepdims=False):
    return asanyarray(obj).max(axis, out, fill_value, keepdims)


amin, amax = min, max


def ptp(obj, axis=None, out=None, fill_value=None, keepdims=False):
    return asanyarray(obj).ptp(axis, out, fill_value, keepdims)


def take(a, indices, axis=None, out=None, mode="raise"):
    return asanyarray(a).take(indices, axis, out, mode)


def transpose(a, axes=None):
    return asanyarray(a).transpose(axes)


def reshape(a, new_shape, order="C"):
    return asanyarray(a).reshape(new_shape, order=order)


def round_(a, decimals=0, out=None):
    return asanyarray(a).round(decimals, out)


round = around = round_


def clip(a, a_min=None, a_max=None, out=None, **kwargs):
    return asanyarray(a).clip(a_min, a_max, out)


def shape(obj):
    return np.shape(getdata(obj))


def size(obj, axis=None):
    return np.size(getdata(obj), axis)


def ndim(obj):
    return np.ndim(getdata(obj))


def argsort(a, axis=None, kind=None, order=None, endwith=True, fill_value=None, *, stable=None):
    """The indices that sort ``a``, masked elements last."""
    a = asanyarray(a)
    if axis is None and a.ndim == 1:
        axis = -1
    return a.argsort(axis, kind, order, endwith, fill_value, stable=stable)


def sort(a, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=None):
    """A sorted copy of ``a``, masked elements last."""
    a = masked_array(a, copy=True)
    if axis is None:
        a = a.ravel()
        axis = 0
    a.sort(axis, kind, order, endwith, fill_value, stable=stable)
    return a


def compress_flat(a):
    return asanyarray(a).compressed()


def resize(x, new_shape):
    """``x`` repeated to ``new_shape``, the mask with it."""
    m = getmask(x)
    r = masked_array(np.resize(getdata(x), new_shape))
    if m is not nomask:
        r._mask = np.resize(m, new_shape)
    return r


def put(a, indices, values, mode="raise"):
    """Sets the flat ``indices`` of ``a`` to ``values``."""
    if not isinstance(a, MaskedArray):
        raise TypeError("put needs a masked array")
    a.put(indices, values, mode)


def putmask(a, mask, values):
    """Sets ``a`` to ``values`` (repeated) where ``mask``, with the mask of ``values``."""
    if not isinstance(a, MaskedArray):
        a = masked_array(a)
    m = getdata(filled(mask, False)) if isinstance(mask, MaskedArray) else np.asarray(mask, dtype=bool)
    if a._hardmask and a._mask is not nomask:
        m = np.logical_and(m, np.logical_not(a._mask))
    np.putmask(a._data, m, getdata(values))
    vm = getmask(values)
    if vm is nomask and a._mask is nomask:
        return
    if a._mask is nomask:
        a._mask = np.zeros(a.shape, dtype=bool)
    np.putmask(a._mask, m, getmaskarray(values))


def expand_dims(a, axis):
    """``a`` with a new axis of length 1 at ``axis``."""
    return asanyarray(a)._map(lambda d: np.expand_dims(d, axis))


def concatenate(arrays, axis=0):
    """The masked arrays joined along ``axis``."""
    return _join(arrays, "concatenate", axis)


def _join(arrays, mode, axis=0):
    pairs = [(getdata(a), getmask(a) if getmask(a) is not nomask else None) for a in arrays]
    d, m = _n._ma_join(pairs, mode, axis)
    first = next((a for a in arrays if isinstance(a, MaskedArray)), None)
    r = _new(d, m, first)
    if m is not None and not m.any():
        r._mask = nomask if _b.all(getmask(a) is nomask for a in arrays) else r._mask
    return r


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
    cf = getdata(filled(condition, False)) if isinstance(condition, MaskedArray) else np.asarray(condition)
    cm = getmaskarray(condition)
    xd, yd = getdata(x), getdata(y)
    xm, ym = getmaskarray(x), getmaskarray(y)
    if x is masked and y is not masked:
        xd, xm = np.zeros((), dtype=yd.dtype), np.ones((), dtype=bool)
    elif y is masked and x is not masked:
        yd, ym = np.zeros((), dtype=xd.dtype), np.ones((), dtype=bool)
    data = np.where(cf, xd, yd)
    mask = np.logical_or(np.where(cf, xm, ym), cm)
    return masked_array(data, mask=make_mask(mask))


def choose(indices, choices, out=None, mode="raise"):
    """``numpy.choose``, masked where the chosen element or the index is."""
    c = getdata(filled(indices, 0)) if isinstance(indices, MaskedArray) else np.asarray(indices)
    masks = [getmaskarray(x) for x in choices]
    data = [getdata(filled(x, 0)) if isinstance(x, MaskedArray) else np.asarray(x) for x in choices]
    m = mask_or(np.choose(c, masks, mode=mode), getmask(indices))
    d = np.choose(c, data, mode=mode)
    r = masked_array(d, mask=m)
    if out is not None:
        out[...] = r
        return out
    return r


def dot(a, b, strict=False, out=None):
    """The product of ``a`` and ``b`` with masked elements as 0; masked where no pair of unmasked elements
    went into an element, or with ``strict`` where any masked one did."""
    _no_out(out)
    a, b = asanyarray(a), asanyarray(b)
    d, m = _n._ma_dot((a._data, _rm(a._mask)), (b._data, _rm(b._mask)), strict)
    return _out(d, m)


def inner(a, b):
    """The inner product with masked elements as 0."""
    return masked_array(np.inner(filled(a, 0) if isinstance(a, MaskedArray) else a,
                                 filled(b, 0) if isinstance(b, MaskedArray) else b))


innerproduct = inner


def outer(a, b):
    """The outer product with masked elements as 0; masked where either element is."""
    fa = getdata(filled(a, 0) if isinstance(a, MaskedArray) else a).ravel()
    fb = getdata(filled(b, 0) if isinstance(b, MaskedArray) else b).ravel()
    d = np.outer(fa, fb)
    if getmask(a) is nomask and getmask(b) is nomask:
        return masked_array(d)
    m = np.logical_or.outer(getmaskarray(a).ravel(), getmaskarray(b).ravel()) \
        if hasattr(np.logical_or, "outer") else np.logical_or(getmaskarray(a).ravel()[:, None],
                                                              getmaskarray(b).ravel()[None, :])
    return masked_array(d, mask=m)


outerproduct = outer


def _conv(f, a, v, mode, propagate_mask):
    am, vm = getmaskarray(a), getmaskarray(v)
    ia, iv = am.astype(np.int64), vm.astype(np.int64)
    if propagate_mask:
        hit = f(ia, np.ones(np.shape(vm), dtype=np.int64), mode=mode) \
            + f(np.ones(np.shape(am), dtype=np.int64), iv, mode=mode)
        mask = hit > 0
        data = f(getdata(a), getdata(v), mode=mode)
    else:
        kept = f(1 - ia, 1 - iv, mode=mode)
        mask = kept == 0
        data = f(filled(a, 0) if isinstance(a, MaskedArray) else getdata(a),
                 filled(v, 0) if isinstance(v, MaskedArray) else getdata(v), mode=mode)
    return masked_array(data, mask=mask)


def convolve(a, v, mode="full", propagate_mask=True):
    """The discrete convolution; masked where a masked element went into it (or, without
    ``propagate_mask``, where only masked ones did)."""
    return _conv(np.convolve, a, v, mode, propagate_mask)


def correlate(a, v, mode="valid", propagate_mask=True):
    """The cross-correlation, masked like ``convolve``."""
    return _conv(np.correlate, a, v, mode, propagate_mask)


def diff(a, /, n=1, axis=-1, prepend=None, append=None):
    """The ``n``-th differences along ``axis``, masked where an element that went in is."""
    a = asanyarray(a)
    if n == 0:
        return a
    if n < 0:
        raise ValueError(f"order must be non-negative but got {n!r}")
    parts = []
    if prepend is not None:
        p = asanyarray(prepend)
        if p.ndim == 0:
            shp = list(a.shape)
            shp[axis] = 1
            p = p._map(lambda d: np.broadcast_to(d, tuple(shp)))
        parts.append(p)
    parts.append(a)
    if append is not None:
        q = asanyarray(append)
        if q.ndim == 0:
            shp = list(a.shape)
            shp[axis] = 1
            q = q._map(lambda d: np.broadcast_to(d, tuple(shp)))
        parts.append(q)
    if len(parts) > 1:
        a = concatenate(parts, axis)
    nd = a.ndim
    hi = [slice(None)] * nd
    lo = [slice(None)] * nd
    hi[axis], lo[axis] = slice(1, None), slice(None, -1)
    for _ in range(n):
        a = a[tuple(hi)] - a[tuple(lo)]
    return a


def allequal(a, b, fill_value=True):
    """Whether ``a`` and ``b`` are equal where neither is masked; masked elements count as equal when
    ``fill_value``."""
    m = mask_or(getmask(a), getmask(b))
    d = np.equal(getdata(a), getdata(b))
    if m is nomask:
        return _b.bool(d.all())
    if not fill_value:
        return False
    return _b.bool(np.logical_or(d, m).all())


def allclose(a, b, masked_equal=True, rtol=1e-5, atol=1e-8):
    """Whether ``a`` and ``b`` are equal within a tolerance where neither is masked."""
    x, y = masked_array(a), masked_array(b)
    if y.dtype.kind not in "fc":
        y = y.astype(np.float64)
    close = logical_or(equal(x, y), less_equal(absolute(x - y), atol + rtol * absolute(y)))
    if close is masked:
        return _b.bool(masked_equal)
    if not isinstance(close, MaskedArray):
        return _b.bool(close)
    return _b.bool(close.filled(masked_equal).all())


def _unsupported(name):
    def f(*args, **kwargs):
        raise NotImplementedError(f"numers.ma.{name} is not supported yet")
    f.__name__ = name
    return f
