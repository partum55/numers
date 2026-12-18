"""Statistics and the ``nan*`` functions."""

from . import _numers as _n
from ._numers import average


def _plain(name, dtype=None, out=None):
    if dtype is not None or out is not None:
        raise NotImplementedError(f"numers: {name} takes no dtype= or out=")


def _nan(name):
    def f(a, axis=None, dtype=None, out=None, keepdims=False, **kw):
        _plain(name, dtype, out)
        if kw.get("initial") is not None or kw.get("where") is not None:
            raise NotImplementedError(f"numers: {name} takes no initial= or where=")
        return _n._nan(name, a, axis, keepdims)
    f.__name__ = name
    return f


nansum, nanprod, nanmean = _nan("nansum"), _nan("nanprod"), _nan("nanmean")


def nanmin(a, axis=None, out=None, keepdims=False, initial=None, where=None):
    _plain("nanmin", None, out)
    return _n._nan("nanmin", a, axis, keepdims)


def nanmax(a, axis=None, out=None, keepdims=False, initial=None, where=None):
    _plain("nanmax", None, out)
    return _n._nan("nanmax", a, axis, keepdims)


def nanvar(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=None, mean=None, correction=None):
    _plain("nanvar", dtype, out)
    return _n._nan("nanvar", a, axis, keepdims, ddof if correction is None else correction)


def nanstd(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=None, mean=None, correction=None):
    _plain("nanstd", dtype, out)
    return _n._nan("nanstd", a, axis, keepdims, ddof if correction is None else correction)


def ptp(a, axis=None, out=None, keepdims=False):
    _plain("ptp", None, out)
    return _n._nan("ptp", a, axis, keepdims)


def nanargmin(a, axis=None, out=None, *, keepdims=False):
    _plain("nanargmin", None, out)
    return _n._nanarg(a, axis, keepdims, False)


def nanargmax(a, axis=None, out=None, *, keepdims=False):
    _plain("nanargmax", None, out)
    return _n._nanarg(a, axis, keepdims, True)


def nancumsum(a, axis=None, dtype=None, out=None):
    _plain("nancumsum", dtype, out)
    return _n._nancum(a, axis, False)


def nancumprod(a, axis=None, dtype=None, out=None):
    _plain("nancumprod", dtype, out)
    return _n._nancum(a, axis, True)


def cumulative_sum(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    return _n._cumulative(x, axis, False, include_initial, dtype, out)


def cumulative_prod(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    return _n._cumulative(x, axis, True, include_initial, dtype, out)


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    _plain("median", None, out)
    return _n._median(a, axis, keepdims, False)


def nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    _plain("nanmedian", None, out)
    return _n._median(a, axis, keepdims, True)


def _q(name, percent, nan):
    def f(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=False, *, weights=None,
          interpolation=None):
        _plain(name, None, out)
        if weights is not None:
            raise NotImplementedError(f"numers: {name} takes no weights=")
        return _n._quantile(a, q, axis, interpolation or method, keepdims, percent, nan)
    f.__name__ = name
    return f


percentile, quantile = _q("percentile", True, False), _q("quantile", False, False)
nanpercentile, nanquantile = _q("nanpercentile", True, True), _q("nanquantile", False, True)


def count_nonzero(a, axis=None, *, keepdims=False):
    from . import asarray
    return (asarray(a) != 0).sum(axis=axis, keepdims=keepdims)
