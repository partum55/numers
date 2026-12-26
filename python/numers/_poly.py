"""The legacy polynomial functions (``numpy.polyval``, ..., highest power first)."""

import warnings

from . import _numers as _n
from ._misc import isscalar
from .exceptions import RankWarning


def poly(seq_of_zeros):
    return _n._legacy("poly", seq_of_zeros)


def roots(p):
    return _n._legacy("roots", p)


def _as_given(out, *given):
    """``out`` as a poly1d if one of the arguments was."""
    return poly1d(out) if any(isinstance(p, poly1d) for p in given) else out


def polyval(p, x):
    if isinstance(x, poly1d):
        out = poly1d(0)
        for c in _n._atleast(p, 1):
            out = out * x + c
        return out
    if isinstance(x, _n.Array) and type(x) is not _n.Array:  # with the arithmetic of the class: a mask, say
        out = x * 0
        for c in _n._atleast(p, 1):
            out = out * x + c
        return out
    return _n._legacy("polyval", p, x)


def polyadd(a1, a2):
    return _as_given(_n._legacy("polyadd", a1, a2), a1, a2)


def polysub(a1, a2):
    return _as_given(_n._legacy("polysub", a1, a2), a1, a2)


def polymul(a1, a2):
    return _as_given(_n._legacy("polymul", a1, a2), a1, a2)


def polydiv(u, v):
    q, r = _n._legacy("polydiv", u, v)
    return _as_given(q, u, v), _as_given(r, u, v)


def polyder(p, m=1):
    return _as_given(_n.polyder(p, m), p)


def polyint(p, m=1, k=None):
    return _as_given(_n.polyint(p, m, k), p)


def polyfit(x, y, deg, rcond=None, full=False, w=None, cov=False):
    mode = "unscaled" if cov == "unscaled" else ("scaled" if cov else "none")
    coef, res, rank, sv, rc, c = _n._fit(None, x, y, [deg], rcond, w, mode)
    if rank != deg + 1 and not full:
        warnings.warn("Polyfit may be poorly conditioned", RankWarning, stacklevel=2)
    if full:
        return coef, res, rank, sv, rc
    return (coef, c) if cov else coef


class poly1d:
    """A polynomial with the given coefficients (highest power first) or, with ``r=True``, roots."""

    __hash__ = None

    def __init__(self, c_or_r, r=False, variable=None):
        if isinstance(c_or_r, poly1d):
            self.__dict__.update(c_or_r.__dict__)
            self.variable = c_or_r.variable if variable is None else variable
            return
        c = _n._atleast(poly(c_or_r) if r else c_or_r, 1)
        if c.ndim > 1:
            raise ValueError("Polynomial must be 1d only.")
        c = _n.trim_zeros(c, "f")
        self.__dict__["coeffs"] = c if len(c) else _n.zeros(1, c.dtype)
        self.variable = "x" if variable is None else variable

    def __setattr__(self, name, value):
        if name in ("c", "coef", "coefficients"):
            name = "coeffs"
        # ``p.coeffs *= 2`` assigns the same array again; nothing else may.
        if name in ("r", "roots", "o", "order") or name == "coeffs" and value is not self.coeffs:
            raise AttributeError("Cannot set attribute")
        self.__dict__[name] = value

    c = coef = coefficients = property(lambda self: self.coeffs)
    order = o = property(lambda self: len(self.coeffs) - 1)
    roots = r = property(lambda self: roots(self.coeffs))

    def __array__(self, dtype=None, copy=None):
        return self.coeffs.__array__(dtype, copy)

    def __repr__(self):
        return f"poly1d({repr(self.coeffs)[6:-1]})"

    def __len__(self):
        return self.order

    def __iter__(self):
        return iter(self.coeffs)

    def __str__(self):
        terms = []
        for power, c in zip(range(self.order, -1, -1), self.coeffs.tolist()):
            if not isinstance(c, complex) or c.imag == 0:
                text = f"{c.real:.4g}"
            elif c.real == 0:
                text = f"{c.imag:.4g}j"
            else:
                text = f"({c.real:.4g} + {c.imag:.4g}j)"
            if text != "0":
                terms.append(text + ("" if power == 0 else f" {self.variable}" if power == 1 else
                                     f" {self.variable}**{power}"))
        if not terms:
            return _raise_power("0")
        return _raise_power(terms[0] + "".join(f" - {t[1:]}" if t[0] == "-" else f" + {t}" for t in terms[1:]))

    def __call__(self, val):
        return polyval(self.coeffs, val)

    def __neg__(self):
        return poly1d(-self.coeffs)

    def __pos__(self):
        return self

    def __mul__(self, other):
        if isscalar(other):
            return poly1d(self.coeffs * other)
        return poly1d(polymul(self.coeffs, poly1d(other).coeffs))

    __rmul__ = __mul__

    def __add__(self, other):
        return poly1d(polyadd(self.coeffs, poly1d(other).coeffs))

    __radd__ = __add__

    def __sub__(self, other):
        return poly1d(polysub(self.coeffs, poly1d(other).coeffs))

    def __rsub__(self, other):
        return poly1d(other) - self

    def __pow__(self, val):
        if not isscalar(val) or int(val) != val or val < 0:
            raise ValueError("Power to non-negative integers only.")
        out = poly1d([1])
        for _ in range(int(val)):
            out = out * self
        return out

    def __truediv__(self, other):
        if isscalar(other):
            return poly1d(self.coeffs / other)
        return tuple(map(poly1d, polydiv(self.coeffs, poly1d(other).coeffs)))

    def __rtruediv__(self, other):
        if isscalar(other):
            return poly1d(other / self.coeffs)
        return poly1d(other) / self

    def __eq__(self, other):
        if not isinstance(other, poly1d):
            return NotImplemented
        return self.coeffs.shape == other.coeffs.shape and (self.coeffs == other.coeffs).all()

    def __getitem__(self, val):
        if not 0 <= val <= self.order:
            return self.coeffs.dtype.type(0)
        return self.coeffs[self.order - val]

    def __setitem__(self, key, val):
        if key < 0:
            raise ValueError("Does not support negative powers.")
        if key > self.order:
            c = _n.zeros(key + 1, self.coeffs.dtype)
            c[key - self.order:] = self.coeffs
            self.__dict__["coeffs"] = c
        self.coeffs[self.order - key] = val

    def integ(self, m=1, k=0):
        """The ``m``-th antiderivative, with the constants ``k``."""
        return poly1d(polyint(self.coeffs, m, k))

    def deriv(self, m=1):
        """The ``m``-th derivative."""
        return poly1d(polyder(self.coeffs, m))


poly1d.__module__ = "numers"


def _raise_power(text, wrap=70):
    """``x**2`` as ``x`` with the power on the line above, in lines of at most ``wrap``."""
    import re
    lines, above, below, at = " ", "", "", 0
    for m in re.finditer(r"\*\*([0-9]*)", text):
        part, power = text[at:m.start()], m[1]
        at = m.end()
        up, down = " " * (len(part) - 1) + power, part + " " * (len(power) - 1)
        if len(below) + len(down) > wrap:
            lines += above + "\n" + below + "\n "
            above, below = up, down
        else:
            above, below = above + up, below + down
    return lines + above + "\n" + below + text[at:]
