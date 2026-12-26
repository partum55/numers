"""``numpy.polynomial``: series in the power, Chebyshev, Legendre, Laguerre, Hermite and HermiteE bases
(lowest power first): the classes ``Polynomial``, ``Chebyshev``, ... and the functions of the modules
``polynomial``, ``chebyshev``, ..., which have the same ones under their prefixes (``polyval``, ``chebval``).
"""

import sys as _sys
import types as _types
import warnings as _warnings

from .. import _docs
from .. import _numers as _n
from ..exceptions import RankWarning as _RankWarning
from . import polyutils
from ._polybase import _SUPERSCRIPTS
from ._polybase import ABCPolyBase as _Base

# The prefix, the class, its name in print, the domain, and ``x`` and ``off + scl*x`` as series.
_BASES = {
    "polynomial": ("poly", "Polynomial", None, [-1., 1.], [0, 1], lambda off, scl: [off, scl]),
    "chebyshev": ("cheb", "Chebyshev", "T", [-1., 1.], [0, 1], lambda off, scl: [off, scl]),
    "legendre": ("leg", "Legendre", "P", [-1., 1.], [0, 1], lambda off, scl: [off, scl]),
    "laguerre": ("lag", "Laguerre", "L", [0., 1.], [1, -1], lambda off, scl: [off + scl, -scl]),
    "hermite": ("herm", "Hermite", "H", [-1., 1.], [0, 1 / 2], lambda off, scl: [off, scl / 2]),
    "hermite_e": ("herme", "HermiteE", "He", [-1., 1.], [0, 1], lambda off, scl: [off, scl]),
}


def _count(n, what, name):
    n = polyutils.as_int(n, what)
    if n < 0:
        raise ValueError(f"{name} must be non-negative")
    return n


def _along(f, c, axis):
    """``f`` of ``c`` along ``axis``, for an ``f`` that works along the first one."""
    axis = polyutils.as_int(axis, "the axis")
    c = _n._atleast(c, 1)
    return _n.moveaxis(f(_n.moveaxis(c, axis, 0)), 0, axis)


def _points(points):
    points = [_n._asarray(x) for x in points]
    if any(x.shape != points[0].shape for x in points):
        names = {2: "x, y", 3: "x, y, z"}.get(len(points), "ordinates")
        raise ValueError(f"{names} are incompatible")
    return points


def _functions(p, make_line):
    """The functions of the basis with the prefix ``p``, by their names without it."""

    def line(off, scl):
        return _n._asarray(make_line(off, scl) if scl != 0 else [off])

    def add(c1, c2):
        return _n._series(p, "add", c1, c2)

    def sub(c1, c2):
        return _n._series(p, "sub", c1, c2)

    def mulx(c):
        return _n._series(p, "mulx", c)

    def mul(c1, c2):
        return _n._series(p, "mul", c1, c2)

    def div(c1, c2):
        return _n._series_div(p, c1, c2)

    def pow(c, pow, maxpower=None if p == "poly" else 16):
        power = int(pow)
        if power != pow or power < 0:
            raise ValueError("Power must be a non-negative integer.")
        if maxpower is not None and power > maxpower:
            raise ValueError("Power is too large")
        return _n._series_pow(p, c, power)

    def val(x, c, tensor=True):
        if isinstance(x, _Base):
            return x._like(_n._series_convert(p, c, x._prefix, x.coef))
        r = _n._series_val(p, x, c, tensor)
        wrap = getattr(x, "_numers_wrap", None)  # a masked array: its mask covers the values too
        return wrap(r) if wrap is not None and getattr(r, "shape", None) == x.shape else r

    def valnd(pts, c):
        return _n._series_val_nd(p, _points(pts), c, False)

    def val2d(x, y, c):
        return valnd((x, y), c)

    def val3d(x, y, z, c):
        return valnd((x, y, z), c)

    def grid2d(x, y, c):
        return _n._series_val_nd(p, [x, y], c, True)

    def grid3d(x, y, z, c):
        return _n._series_val_nd(p, [x, y, z], c, True)

    def der(c, m=1, scl=1, axis=0):
        m = _count(m, "the order of derivation", "The order of derivation")
        if isinstance(scl, complex) or getattr(scl, "dtype", _n.dtype("f8")).kind == "c":
            c, scl = _n._asarray(c) * scl ** m, 1
        return _along(lambda c: _n._series_der(p, c, m, scl), c, axis)

    def int_(c, m=1, k=[], lbnd=0, scl=1, axis=0):  # noqa: B006 (NumPy's signature)
        try:
            k = list(k)
        except TypeError:
            k = [k]
        m = _count(m, "the order of integration", "The order of integration")
        if len(k) > m:
            raise ValueError("Too many integration constants")
        for value, name in ((lbnd, "lbnd"), (scl, "scl")):
            if _n._asarray(value).ndim:
                raise ValueError(f"{name} must be a scalar.")
        return _along(lambda c: _n._series_int(p, c, m, k, lbnd, scl), c, axis)

    def vander(x, deg):
        return _n._series_vander(p, [x], [_count(deg, "deg", "deg")])

    def vander2d(x, y, deg):
        return _vander_nd((x, y), deg)

    def vander3d(x, y, z, deg):
        return _vander_nd((x, y, z), deg)

    def _vander_nd(points, degs):
        if len(degs) != len(points):
            raise ValueError(f"Expected {len(points)} dimensions of degrees, got {len(degs)}")
        return _n._series_vander(p, list(points), [_count(d, "deg", "deg") for d in degs])

    def fit(x, y, deg, rcond=None, full=False, w=None):
        x, y, deg = _n._asarray(x), _n._asarray(y), _n._asarray(deg)
        if deg.ndim > 1 or deg.dtype.kind not in "iu" or deg.size == 0:
            raise TypeError("deg must be an int or non-empty 1-D array of int")
        if deg.min() < 0:
            raise ValueError("expected deg >= 0")
        if x.ndim != 1:
            raise TypeError("expected 1D vector for x")
        if x.size == 0:
            raise TypeError("expected non-empty vector for x")
        if y.ndim < 1 or y.ndim > 2:
            raise TypeError("expected 1D or 2D array for y")
        if len(x) != len(y):
            raise TypeError("expected x and y to have same length")
        if w is not None:
            w = _n._asarray(w)
            if w.ndim != 1:
                raise TypeError("expected 1D vector for w")
            if len(x) != len(w):
                raise TypeError("expected x and w to have same length")
        degs = deg.tolist() if deg.ndim else list(range(int(deg) + 1))
        coef, res, rank, sv, rcond, _ = _n._fit(p, x, y, degs, rcond, w)
        if full:
            return coef, [res, rank, sv, rcond]
        if rank != len(degs):
            _warnings.warn("The fit may be poorly conditioned", _RankWarning, stacklevel=2)
        return coef

    def fromroots(roots):
        return _n._series(p, "fromroots", roots)

    def companion(c):
        return _n._series(p, "companion", c)

    def roots(c):
        return _n._series(p, "roots", c)

    def gauss(deg):
        deg = polyutils.as_int(deg, "deg")
        if deg <= 0:
            raise ValueError("deg must be a positive integer")
        return _n._series_gauss(p, deg)

    def weight(x):
        return _n._series(p, "weight", x)

    fs = {f.__name__.rstrip("_"): f for f in (
        line, add, sub, mulx, mul, div, pow, val, valnd, val2d, val3d, grid2d, grid3d, der, int_, vander, vander2d,
        vander3d, fit, fromroots, companion, roots, gauss, weight)}
    if p == "poly":
        del fs["gauss"], fs["weight"]
    return fs


def _module(name, p, cls, basis_name, domain, x, make_line):
    m = _types.ModuleType(f"{__name__}.{name}", f"Series in the basis of ``{cls}``: ``{p}val``, ``{p}add``, ...")

    def public(names):
        for key, (suffix, f) in names.items():
            f.__name__ = f.__qualname__ = key
            f.__module__ = m.__name__
            f.__doc__ = f.__doc__ or _docs.series(m.__name__, key, suffix)
            setattr(m, key, f)

    fs = _functions(p, make_line)
    public({p + suffix: (suffix, f) for suffix, f in fs.items()})
    if p != "poly":
        public({f"{p}2poly": ("2poly", lambda c: _n._series_convert(p, c, "poly")),
                f"poly2{p}": ("poly2", lambda pol: _n._series_convert("poly", pol, p))})
    setattr(m, p + "trim", polyutils.trimcoef)
    for key, value in (("zero", [0]), ("one", [1]), ("x", x), ("domain", domain)):
        setattr(m, p + key, _n._asarray(value))

    body = {f"_{key}": staticmethod(fs[key]) for key in (
        "add", "sub", "mul", "div", "pow", "val", "int", "der", "fit", "line", "roots", "fromroots")}
    body |= {"_prefix": p, "basis_name": basis_name, "domain": _n._asarray(domain), "window": _n._asarray(domain),
             "__module__": m.__name__, "__doc__": f"A series in the basis of ``{m.__name__}``.\n\n{_Base.__doc__}"}
    setattr(m, cls, type(cls, (_Base,), body))
    _sys.modules[m.__name__] = m
    return m


for _name, (_p, _cls, *_rest) in _BASES.items():
    globals()[_name] = _m = _module(_name, _p, _cls, *_rest)
    globals()[_cls] = getattr(_m, _cls)


def polyvalfromroots(x, r, tensor=True):
    """The polynomial with the roots ``r`` along the first axis, at ``x``."""
    if not tensor and _n._asarray(x).ndim >= _n._atleast(r, 1).ndim:
        raise ValueError("x.ndim must be < r.ndim when tensor == False")
    return _n._val_from_roots(x, r, tensor)


def _npts(npts, least):
    n = int(npts)
    if n != npts:
        raise ValueError("npts must be integer")
    if n < least:
        raise ValueError(f"npts must be >= {least}")
    return n


def chebpts1(npts):
    """The roots of the Chebyshev polynomial of the degree ``npts``."""
    return _n._chebpts(1, _npts(npts, 1))


def chebpts2(npts):
    """The ``npts`` extrema of the Chebyshev polynomial of the degree ``npts - 1``."""
    return _n._chebpts(2, _npts(npts, 2))


def chebinterpolate(func, deg, args=()):
    """The series of the degree ``deg`` that equals ``func(x, *args)`` at the points ``chebpts1(deg + 1)``."""
    deg = _n._asarray(deg)
    if deg.ndim > 0 or deg.dtype.kind not in "iu":
        raise TypeError("deg must be an int")
    if deg < 0:
        raise ValueError("expected deg >= 0")
    n = int(deg) + 1
    x = chebpts1(n)
    c = _n._product("dot", _n._series_vander("cheb", [x], [n - 1]).T, func(x, *args), None)
    c[0] /= n
    c[1:] /= 0.5 * n
    return c


def _interpolate(cls, func, deg, domain=None, args=()):
    """The series that interpolates ``func`` at the Chebyshev points of ``domain``."""
    domain = cls.domain if domain is None else domain
    return cls(chebinterpolate(lambda x: func(polyutils.mapdomain(x, cls.window, domain), *args), deg), domain=domain)


Polynomial._str_term_unicode = classmethod(
    lambda cls, i, arg: f"·{arg}" if i == "1" else f"·{arg}{i.translate(_SUPERSCRIPTS)}")
Polynomial._str_term_ascii = staticmethod(lambda i, arg: f" {arg}" if i == "1" else f" {arg}**{i}")


def _latex_term(i, arg_str, needs_parens):
    arg = rf"\left({arg_str}\right)" if needs_parens else arg_str
    return "1" if i == 0 else arg if i == 1 else f"{arg}^{{{i}}}"


Polynomial._repr_latex_term = staticmethod(_latex_term)
Chebyshev.interpolate = classmethod(_interpolate)
for _m, _fs in ((polynomial, [polyvalfromroots]), (chebyshev, [chebpts1, chebpts2, chebinterpolate])):
    for _f in _fs:
        _f.__module__ = _m.__name__
        setattr(_m, _f.__name__, _f)

__all__ = ["polyutils", "set_default_printstyle", *_BASES, *(cls for _, cls, *_ in _BASES.values())]


def set_default_printstyle(style):
    """Sets how ``str`` writes series: ``'unicode'`` or ``'ascii'``."""
    if style not in ("unicode", "ascii"):
        raise ValueError(f"Unsupported format string '{style}'. Valid options are 'ascii' and 'unicode'")
    _Base._use_unicode = style == "unicode"
