"""Statistics and the ``nan*`` functions."""

from . import _numers as _n
from ._methods import _about, _masked_aware

average = _masked_aware(_n.average)


def _through_mask(f, name):
    """``f`` of the Rust core, whose second argument is the array for ``_nan`` and the first for the others."""
    at = 1 if name == "_nan" else 0

    def g(*args):
        own = getattr(type(args[at]), "_numers_functions", None)
        return f(*args) if own is None else own[name](*args)
    return g


_nan, _nanarg, _nancum = (_through_mask(getattr(_n, name), name) for name in ("_nan", "_nanarg", "_nancum"))


def nansum(a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=None):
    return _nan("nansum", a, axis, keepdims, 0, dtype, out, initial, where)


def nanprod(a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=None):
    return _nan("nanprod", a, axis, keepdims, 0, dtype, out, initial, where)


def nanmean(a, axis=None, dtype=None, out=None, keepdims=False, *, where=None):
    return _nan("nanmean", a, axis, keepdims, 0, dtype, out, None, where)


def nanmin(a, axis=None, out=None, keepdims=False, initial=None, where=None):
    return _nan("nanmin", a, axis, keepdims, 0, None, out, initial, where)


def nanmax(a, axis=None, out=None, keepdims=False, initial=None, where=None):
    return _nan("nanmax", a, axis, keepdims, 0, None, out, initial, where)


def _spread(name):
    def f(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=None, mean=None, correction=None):
        if correction is not None:
            if ddof != 0:
                raise ValueError("ddof and correction can't be provided simultaneously.")
            ddof = correction
        if mean is not None:
            return _about(name, a, mean, axis, keepdims, ddof, dtype, out, where)
        return _nan(name, a, axis, keepdims, ddof, dtype, out, None, where)
    f.__name__ = f.__qualname__ = name
    return f


nanvar, nanstd = _spread("nanvar"), _spread("nanstd")


def ptp(a, axis=None, out=None, keepdims=False):
    return _n._nan("ptp", a, axis, keepdims, 0, None, out)


def nanargmin(a, axis=None, out=None, *, keepdims=False):
    return _nanarg(a, axis, keepdims, False, out)


def nanargmax(a, axis=None, out=None, *, keepdims=False):
    return _nanarg(a, axis, keepdims, True, out)


def nancumsum(a, axis=None, dtype=None, out=None):
    return _nancum(a, axis, False, dtype, out)


def nancumprod(a, axis=None, dtype=None, out=None):
    return _nancum(a, axis, True, dtype, out)


def cumulative_sum(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    return _n._cumulative(x, axis, False, include_initial, dtype, out)


def cumulative_prod(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    return _n._cumulative(x, axis, True, include_initial, dtype, out)


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    return _n._median(a, axis, keepdims, False, out)


def nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    return _n._median(a, axis, keepdims, True, out)


def _q(name, percent, nan):
    def f(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=False, *, weights=None):
        return _n._quantile(a, q, axis, out, method, keepdims, weights, percent, nan)
    f.__name__ = f.__qualname__ = name
    return f


percentile, quantile = _q("percentile", True, False), _q("quantile", False, False)
nanpercentile, nanquantile = _q("nanpercentile", True, True), _q("nanquantile", False, True)


def count_nonzero(a, axis=None, *, keepdims=False):
    if axis is None and not keepdims:
        return _n._count_nonzero(a)
    from . import asarray
    return asarray(a).astype(bool).sum(axis=axis, keepdims=keepdims)
