"""The legacy polynomial functions (``numpy.polyval``, ..., highest power first)."""

from . import _numers as _n
from ._numers import polyder, polyint


def poly(seq_of_zeros):
    return _n._legacy("poly", seq_of_zeros)


def roots(p):
    return _n._legacy("roots", p)


def polyval(p, x):
    return _n._legacy("polyval", p, x)


def polyadd(a1, a2):
    return _n._legacy("polyadd", a1, a2)


def polysub(a1, a2):
    return _n._legacy("polysub", a1, a2)


def polymul(a1, a2):
    return _n._legacy("polymul", a1, a2)


def polydiv(u, v):
    return _n._legacy("polydiv", u, v)


def polyfit(x, y, deg, rcond=None, full=False, w=None, cov=False):
    mode = "unscaled" if cov == "unscaled" else ("scaled" if cov else "none")
    coef, res, rank, sv, rc, c = _n._fit(None, x, y, deg, rcond, w, mode)
    if full:
        return coef, res, rank, sv, rc
    return (coef, c) if cov else coef
