"""``numpy.polynomial``: series functions for the power, Chebyshev, Legendre, Laguerre, Hermite and
HermiteE bases (lowest power first). The convenience classes (``Polynomial``, ...) are not ported.
"""

import sys as _sys
import types as _types

from .. import _numers as _n

_BASES = {"polynomial": "poly", "chebyshev": "cheb", "legendre": "leg", "laguerre": "lag", "hermite": "herm",
          "hermite_e": "herme"}


def _module(name, p):
    m = _types.ModuleType(f"{__name__}.{name}", f"numpy.polynomial.{name} functions ({p}val, {p}add, ...).")

    def val(x, c, tensor=True):
        return _n._series(p, "val", x, c)

    def add(c1, c2):
        return _n._series(p, "add", c1, c2)

    def sub(c1, c2):
        return _n._series(p, "sub", c1, c2)

    def der(c, m=1, scl=1, axis=0):
        if axis != 0:
            raise NotImplementedError("numers: der takes no axis=")
        return _n._series(p, "der", c, None, m, scl)

    def vander(x, deg):
        return _n._series(p, "vander", x, None, 1, 1.0, deg)

    def fit(x, y, deg, rcond=None, full=False, w=None):
        coef, res, rank, sv, rc, _ = _n._fit(p, x, y, deg, rcond, w)
        return (coef, [res, rank, sv, rc]) if full else coef

    for suffix, f in (("val", val), ("add", add), ("sub", sub), ("der", der), ("vander", vander), ("fit", fit)):
        f.__name__ = f.__qualname__ = p + suffix
        f.__module__ = m.__name__
        setattr(m, p + suffix, f)
    _sys.modules[m.__name__] = m
    return m


for _name, _p in _BASES.items():
    globals()[_name] = _module(_name, _p)


def __getattr__(name):
    raise AttributeError(f"numers.polynomial.{name} is not implemented yet")
