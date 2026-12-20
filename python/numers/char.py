"""``numpy.char``, the legacy string module: ``numers.strings`` plus its old extras. Its
comparisons ignore trailing whitespace. ``chararray`` makes a plain ``Array``: numers has one
array type."""

import math as _math

import numers as _np

from . import _numers as _n
from ._scalars import bytes_, character, str_
from .strings import (add, capitalize, center, count, decode, encode, endswith, expandtabs, find, index, isalnum,
                      isalpha, isdecimal, isdigit, islower, isnumeric, isspace, istitle, isupper, ljust, lower,
                      lstrip, mod, replace, rfind, rindex, rjust, rstrip, slice, startswith, str_len, strip,
                      swapcase, title, translate, upper, zfill)
from . import strings as _strings

_COMPARE = {"==": "equal", "!=": "not_equal", "<": "less", "<=": "less_equal", ">": "greater",
            ">=": "greater_equal"}


def compare_chararrays(a1, a2, cmp, rstrip):  # noqa: F811  (NumPy's parameter name)
    """``a1 cmp a2`` for ``cmp`` one of ``== != < <= > >=``, without trailing whitespace if
    ``rstrip``."""
    if isinstance(cmp, bytes):
        cmp = cmp.decode("ascii", "replace")
    if cmp not in _COMPARE:
        raise ValueError("comparison must be '==', '!=', '<', '>', '<=', '>='")
    if rstrip:
        a1, a2 = _strings.rstrip(a1), _strings.rstrip(a2)
    return getattr(_strings, _COMPARE[cmp])(a1, a2)


def equal(x1, x2):
    """``x1 == x2`` without trailing whitespace."""
    return compare_chararrays(x1, x2, "==", True)


def not_equal(x1, x2):
    """``x1 != x2`` without trailing whitespace."""
    return compare_chararrays(x1, x2, "!=", True)


def less(x1, x2):
    """``x1 < x2`` without trailing whitespace."""
    return compare_chararrays(x1, x2, "<", True)


def less_equal(x1, x2):
    """``x1 <= x2`` without trailing whitespace."""
    return compare_chararrays(x1, x2, "<=", True)


def greater(x1, x2):
    """``x1 > x2`` without trailing whitespace."""
    return compare_chararrays(x1, x2, ">", True)


def greater_equal(x1, x2):
    """``x1 >= x2`` without trailing whitespace."""
    return compare_chararrays(x1, x2, ">=", True)


def multiply(a, i):
    """Each string ``i`` times; ``i`` must be integers."""
    i = _np.asarray(i)
    if i.dtype.kind not in "iub":
        raise ValueError("Can only multiply by integers")
    return _strings.multiply(a, i)


def _stack(parts):
    width = max(p.dtype.itemsize for p in parts) // (4 if parts[0].dtype.kind == "U" else 1)
    dtype = f"{parts[0].dtype.kind}{max(width, 1)}"
    return _np.stack([p.astype(dtype) for p in parts], axis=-1)


def partition(a, sep):
    """``numers.strings.partition`` with its three parts on a new last axis."""
    return _stack(_strings.partition(a, sep))


def rpartition(a, sep):
    """``numers.strings.rpartition`` with its three parts on a new last axis."""
    return _stack(_strings.rpartition(a, sep))


def join(sep, seq):
    """The characters of each string of ``seq`` with ``sep`` between them."""
    return _n._strings("join", sep, seq)


def split(a, sep=None, maxsplit=None):
    """Needs arrays of lists (dtype ``object``), which numers does not have."""
    raise NotImplementedError("numers.char.split needs object arrays, which numers does not have")


def rsplit(a, sep=None, maxsplit=None):
    """Needs arrays of lists (dtype ``object``), which numers does not have."""
    raise NotImplementedError("numers.char.rsplit needs object arrays, which numers does not have")


def splitlines(a, keepends=None):
    """Needs arrays of lists (dtype ``object``), which numers does not have."""
    raise NotImplementedError("numers.char.splitlines needs object arrays, which numers does not have")


def array(obj, itemsize=None, copy=True, unicode=None, order=None):
    """A string array of ``obj``: ``str_`` if ``unicode`` (or ``obj`` holds ``str``), ``bytes_``
    otherwise, ``itemsize`` characters wide if given."""
    if isinstance(obj, (str, bytes)):
        obj = [obj]
    a = _np.asarray(obj, order=order)
    if unicode is None:
        unicode = a.dtype.kind == "U"
    kind = "U" if unicode else "S"
    if a.dtype.kind == kind and itemsize is None:
        return a.copy() if copy else a
    return _np.array(obj, dtype=f"{kind}{itemsize or ''}")


def asarray(obj, itemsize=None, unicode=None, order=None):
    """``array`` without a copy where none is needed."""
    return array(obj, itemsize, False, unicode, order)


def chararray(shape, itemsize=1, unicode=False, buffer=None, offset=0, strides=None, order="C"):
    """A string array of ``shape``: zeros, or the bytes of ``buffer`` from ``offset``. A plain
    ``Array``, not a subclass."""
    if strides is not None:
        raise NotImplementedError("numers.char.chararray does not take strides")
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    dtype = f"{'U' if unicode else 'S'}{itemsize}"
    if buffer is None:
        return _np.zeros(shape, dtype, order)
    return _np.frombuffer(buffer, dtype, _math.prod(shape), offset).reshape(shape, order=order)


def __getattr__(name):
    raise AttributeError(f"numers.char.{name} is not implemented yet")
