"""Numerical helpers: comparisons, differences, convolution, interpolation, histograms, complex helpers."""

from . import _numers as _n
from ._methods import _masked_aware
from ._numers import (convolve, corrcoef, correlate, cov, digitize, ediff1d, histogram, histogram_bin_edges, interp,
                      iscomplexobj, isrealobj, nan_to_num, real_if_close, trapezoid, unwrap)

diff, gradient = _masked_aware(_n.diff), _masked_aware(_n.gradient)


def isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    return _n._compare("isclose", a, b, rtol, atol, equal_nan)


def allclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    return _n._compare("allclose", a, b, rtol, atol, equal_nan)


def array_equal(a1, a2, equal_nan=False):
    return _n._compare("array_equal", a1, a2, 0, 0, equal_nan)


def array_equiv(a1, a2):
    return _n._compare("array_equiv", a1, a2, 0, 0)


def _unary(kind):
    def f(x, out=None):
        return _n._unary(kind, x, out=out)
    f.__name__ = f.__qualname__ = kind
    return f


isposinf, isneginf, fix = _unary("isposinf"), _unary("isneginf"), _masked_aware(_unary("fix"))


def sinc(x):
    return _n._unary("sinc", x)


def i0(x):
    return _n._unary("i0", x)


def iscomplex(x):
    return _n._unary("iscomplex", x)


def isreal(x):
    return _n._unary("isreal", x)


def sort_complex(a):
    return _n._unary("sort_complex", a)


def angle(z, deg=False):
    return _n._unary("angle", z, deg)


def real(val):
    if isinstance(val, (_n.Array, int, float, complex)):  # a number stays a number, as in NumPy
        return val.real
    from . import asarray
    return asarray(val).real


def imag(val):
    if isinstance(val, (_n.Array, int, float, complex)):
        return val.imag
    from . import asarray
    return asarray(val).imag


def histogramdd(sample, bins=10, range=None, density=None, weights=None):
    from . import asarray, ndim
    if hasattr(sample, "shape") and len(sample.shape) == 2:  # (N, D): a column for each coordinate
        s = asarray(sample)
        cols = [s[:, k] for k in builtins_range(s.shape[1])]
    elif len(sample) and all(ndim(c) == 0 for c in sample):  # one coordinate
        cols = [sample]
    else:
        cols = list(sample)
    if isinstance(bins, str) or not hasattr(bins, "__len__"):
        bins = [bins] * len(cols)
    if len(bins) != len(cols):
        raise ValueError("The dimension of bins must be equal to the dimension of the sample x.")
    for i, b in enumerate(bins):
        if not isinstance(b, str) and ndim(b) == 0 and b < 1:
            raise ValueError(f"`bins[{i}]` must be positive, when an integer")
    range = None if range is None else list(range)
    return _n._histogramdd(cols, list(bins), range, bool(density), weights)


def histogram2d(x, y, bins=10, range=None, density=None, weights=None):
    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")
    range = None if range is None else list(range)
    if isinstance(bins, (int, str)) or (hasattr(bins, "__len__") and len(bins) != 2):
        bins = [bins, bins]
    h, (ex, ey) = _n._histogramdd([x, y], list(bins), range, bool(density), weights)
    return h, ex, ey


import builtins as _builtins

builtins_range = _builtins.range
