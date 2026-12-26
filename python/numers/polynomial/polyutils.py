"""Helpers of the series functions and classes (``numpy.polynomial.polyutils``)."""

import operator

from .. import _numers as _n
from .._config import get_printoptions
from .._misc import format_float_positional, format_float_scientific
from .._scalars import floating, generic

__all__ = ["as_series", "format_float", "getdomain", "mapdomain", "mapparms", "trimcoef", "trimseq"]


def as_series(alist, trim=True):
    """The items as 1-d arrays of one floating-point or complex dtype, without trailing zeros if ``trim``."""
    return _n._as_series(list(alist), trim)


def trimseq(seq):
    """``seq`` without its trailing zeros, but for the first item."""
    n = len(seq)
    while n > 1 and seq[n - 1] == 0:
        n -= 1
    return seq[:n]


def trimcoef(c, tol=0):
    """``c`` without trailing coefficients whose absolute values are at most ``tol``."""
    return _n._trimcoef(c, tol)


def getdomain(x):
    """The smallest interval, or rectangle in the complex plane, with all points ``x``: its two corners."""
    [x] = as_series([x], trim=False)
    if x.dtype.kind == "c":
        re, im = x.real, x.imag
        return _n._asarray([complex(re.min(), im.min()), complex(re.max(), im.max())], x.dtype)
    return _n._asarray([x.min(), x.max()])


def mapparms(old, new):
    """``(offset, scale)`` of the linear map from the domain ``old`` to ``new``."""
    length = old[1] - old[0]
    return (old[1] * new[0] - old[0] * new[1]) / length, (new[1] - new[0]) / length


def mapdomain(x, old, new):
    """The points ``x`` (or a polynomial) after the linear map from the domain ``old`` to ``new``."""
    from ._polybase import ABCPolyBase
    if type(x) not in (int, float, complex) and not isinstance(x, (generic, ABCPolyBase)):
        from .. import asanyarray
        x = asanyarray(x)
    off, scl = mapparms(old, new)
    return off + scl * x


def as_int(x, what):
    try:
        return operator.index(x)
    except TypeError:
        raise TypeError(f"{what} must be an integer, received {x}") from None


def format_float(x, parens=False):
    """``x`` as the classes print their coefficients, by the print options."""
    if not isinstance(x, floating):
        return str(x)
    opts = get_printoptions()
    if x != x:  # noqa: PLR0124 (NaN)
        return opts["nanstr"]
    if abs(x) == float("inf"):
        return opts["infstr"]
    fixed = opts["floatmode"] == "fixed"
    kw = {"precision": opts["precision"], "unique": not fixed, "trim": "k" if fixed else "0", "sign": opts["sign"] == "+"}
    if x != 0 and not 10 ** min(0, -(opts["precision"] - 1) // 2) <= abs(x) < 1e8:
        text = format_float_scientific(x, **kw)
        return f"({text})" if parens else text
    return format_float_positional(x, fractional=True, **kw)
