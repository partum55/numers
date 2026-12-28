"""The base of ``Polynomial``, ``Chebyshev``, ...: a series with a domain, a window and a symbol."""

import numbers
import os

from .. import _numers as _n
from .._config import get_printoptions
from .._create import linspace
from . import polyutils as pu

_SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _pair(values, what):
    [a] = pu.as_series([values], trim=False)
    if len(a) != 2:
        raise ValueError(f"{what} has wrong number of elements.")
    return a


def _same(a, b):
    return bool((a == b).all())


class ABCPolyBase:
    """An immutable series ``coef[0]*P_0(u) + coef[1]*P_1(u) + ...``, where ``u`` is ``x`` after the linear
    map from ``domain`` to ``window``. ``symbol`` is the name of the variable in print.

    The subclasses have the functions of their basis as ``_add``, ``_mul``, ..."""

    __hash__ = None
    __array_ufunc__ = None  # operators of NumPy arrays leave the work to those here
    maxpower = 100
    basis_name = None
    _use_unicode = os.name != "nt"

    def __init__(self, coef, domain=None, window=None, symbol="x"):
        [self.coef] = pu.as_series([coef], trim=False)
        if domain is not None:
            self.domain = _pair(domain, "Domain")
        if window is not None:
            self.window = _pair(window, "Window")
        if not isinstance(symbol, str):
            raise TypeError("Symbol must be a non-empty string")
        if not symbol.isidentifier():
            raise ValueError("Symbol string must be a valid Python identifier")
        self._symbol = symbol

    @property
    def symbol(self):
        return self._symbol

    def _like(self, coef):
        """The series ``coef`` with this domain, window and symbol."""
        return self.__class__(coef, self.domain, self.window, self.symbol)

    def _coef_of(self, other):
        """The coefficients of ``other``, which is ``other`` itself if it is no series."""
        if not isinstance(other, ABCPolyBase):
            return other
        if not isinstance(other, self.__class__):
            raise TypeError("Polynomial types differ")
        if not _same(self.domain, other.domain):
            raise TypeError("Domains differ")
        if not _same(self.window, other.window):
            raise TypeError("Windows differ")
        if self.symbol != other.symbol:
            raise ValueError("Polynomial symbols differ")
        return other.coef

    def has_samecoef(self, other):
        return len(self.coef) == len(other.coef) and _same(self.coef, other.coef)

    def has_samedomain(self, other):
        return _same(self.domain, other.domain)

    def has_samewindow(self, other):
        return _same(self.window, other.window)

    def has_sametype(self, other):
        return isinstance(other, self.__class__)

    # Text

    def __repr__(self):
        coef, domain, window = (repr(a)[6:-1] for a in (self.coef, self.domain, self.window))
        return f"{type(self).__name__}({coef}, domain={domain}, window={window}, symbol='{self.symbol}')"

    def __str__(self):
        return self._text(self._use_unicode)

    def __format__(self, spec):
        if spec not in ("", "ascii", "unicode"):
            raise ValueError(f"Unsupported format string '{spec}' passed to {self.__class__}.__format__. "
                             "Valid options are 'ascii' and 'unicode'")
        return self._text(spec == "unicode") if spec else str(self)

    def _argument(self, number):
        """The mapped variable (``1.0 + 2.0x``), and whether it is more than the symbol."""
        off, scale = self.mapparms()
        x = self.symbol if scale == 1 else number(scale) + self.symbol
        return (x if off == 0 else f"{number(off)} + {x}"), not (off == 0 and scale == 1)

    def _text(self, unicode):
        width = max(get_printoptions().get("linewidth", 75), 1)
        arg, compound = self._argument(pu.format_float)
        term = self._str_term_unicode if unicode else self._str_term_ascii
        out, last = pu.format_float(self.coef[0]), len(self.coef) - 1
        for i, c in enumerate(self.coef[1:], 1):
            if self.coef.dtype.kind == "c":
                text = f"+ {c}"
            else:
                text = "+ " + pu.format_float(c, parens=True) if c >= 0 else "- " + pu.format_float(-c, parens=True)
            text += term(str(i), f"({arg})" if compound else arg)
            # The sign and the space of the next term must fit on the line too.
            length = len(out) - out.rfind("\n") + len(text) + (2 if i < last else 0)
            out += " " + (text.replace(" ", "\n", 1) if length >= width else text)
        return out

    @classmethod
    def _need_name(cls, method):
        if cls.basis_name is None:
            raise NotImplementedError(f"Subclasses must define either a basis_name, or override {method}")

    @classmethod
    def _str_term_unicode(cls, i, arg_str):
        cls._need_name("_str_term_unicode(cls, i, arg_str)")
        return f"·{cls.basis_name}{i.translate(_SUBSCRIPTS)}({arg_str})"

    @classmethod
    def _str_term_ascii(cls, i, arg_str):
        cls._need_name("_str_term_ascii(cls, i, arg_str)")
        return f" {cls.basis_name}_{i}({arg_str})"

    @classmethod
    def _repr_latex_term(cls, i, arg_str, needs_parens):
        cls._need_name("_repr_latex_term(i, arg_str, needs_parens)")
        return f"{{{cls.basis_name}}}_{{{i}}}({arg_str})"

    @staticmethod
    def _repr_latex_scalar(x, parens=False):
        return rf"\text{{{pu.format_float(x, parens=parens)}}}"

    def _repr_latex_(self):
        number = self._repr_latex_scalar
        arg, compound = self._argument(number)
        parts = []
        for i, c in enumerate(self.coef):
            if i == 0:
                part = number(c)
            elif self.coef.dtype.kind == "c":
                part = f" + ({number(c)})"
            else:
                part = f" + {number(c, parens=True)}" if c >= 0 else f" - {number(-c, parens=True)}"
            term = self._repr_latex_term(i, arg, compound)
            if term != "1":
                part += rf"\,{term}"
            parts.append(rf"\color{{LightGray}}{{{part}}}" if c == 0 else part)
        return rf"${self.symbol} \mapsto {''.join(parts)}$"

    # Arithmetic

    def __call__(self, arg):
        return self._val(pu.mapdomain(arg, self.domain, self.window), self.coef)

    def __iter__(self):
        return iter(self.coef)

    def __len__(self):
        return len(self.coef)

    def __neg__(self):
        return self._like(-self.coef)

    def __pos__(self):
        return self

    def _apply(self, f, a, b):
        try:
            out = f(a, b)
        except ZeroDivisionError:
            raise
        except Exception:  # noqa: BLE001 (as NumPy: the other operand may know how)
            return NotImplemented
        return tuple(map(self._like, out)) if isinstance(out, tuple) else self._like(out)

    def __add__(self, other):
        return self._apply(self._add, self.coef, self._coef_of(other))

    def __radd__(self, other):
        return self._apply(self._add, other, self.coef)

    def __sub__(self, other):
        return self._apply(self._sub, self.coef, self._coef_of(other))

    def __rsub__(self, other):
        return self._apply(self._sub, other, self.coef)

    def __mul__(self, other):
        return self._apply(self._mul, self.coef, self._coef_of(other))

    def __rmul__(self, other):
        return self._apply(self._mul, other, self.coef)

    def __divmod__(self, other):
        return self._apply(self._div, self.coef, self._coef_of(other))

    def __rdivmod__(self, other):
        return self._apply(self._div, other, self.coef)

    def __floordiv__(self, other):
        res = self.__divmod__(other)
        return res if res is NotImplemented else res[0]

    def __rfloordiv__(self, other):
        res = self.__rdivmod__(other)
        return res if res is NotImplemented else res[0]

    def __mod__(self, other):
        res = self.__divmod__(other)
        return res if res is NotImplemented else res[1]

    def __rmod__(self, other):
        res = self.__rdivmod__(other)
        return res if res is NotImplemented else res[1]

    def __truediv__(self, other):
        # A quotient of series would not end; division by a number is exact.
        if not isinstance(other, numbers.Number) or isinstance(other, bool):
            raise TypeError(f"unsupported types for true division: '{type(self)}', '{type(other)}'")
        return self.__floordiv__(other)

    def __pow__(self, other):
        return self._like(self._pow(self.coef, other, maxpower=self.maxpower))

    def __eq__(self, other):
        return (isinstance(other, self.__class__) and self.has_samedomain(other) and self.has_samewindow(other)
                and self.has_samecoef(other) and self.symbol == other.symbol)

    # Other series

    def copy(self):
        return self._like(self.coef)

    def degree(self):
        """The number of coefficients less one, zeros included."""
        return len(self) - 1

    def cutdeg(self, deg):
        """The series without its terms above the degree ``deg``."""
        return self.truncate(deg + 1)

    def trim(self, tol=0):
        """The series without trailing coefficients whose absolute values are at most ``tol``."""
        return self._like(pu.trimcoef(self.coef, tol))

    def truncate(self, size):
        """The series of the first ``size`` coefficients."""
        n = int(size)
        if n != size or n < 1:
            raise ValueError("size must be a positive integer")
        return self._like(self.coef[:n])

    def convert(self, domain=None, kind=None, window=None):
        """The same polynomial as a series of the class ``kind`` with another domain and window."""
        kind = self.__class__ if kind is None else kind
        return self(kind.identity(domain, window=window, symbol=self.symbol))

    def mapparms(self):
        """``(off, scl)`` of the map ``off + scl*x`` from the domain to the window."""
        return pu.mapparms(self.domain, self.window)

    def integ(self, m=1, k=[], lbnd=None):  # noqa: B006 (NumPy's signature)
        """The ``m``-th antiderivative, with the constants ``k`` as its values at ``lbnd`` (default: where the mapped variable is 0)."""
        off, scl = self.mapparms()
        return self._like(self._int(self.coef, m, k, 0 if lbnd is None else off + scl * lbnd, 1. / scl))

    def deriv(self, m=1):
        """The ``m``-th derivative."""
        return self._like(self._der(self.coef, m, self.mapparms()[1]))

    def roots(self):
        return pu.mapdomain(self._roots(self.coef), self.window, self.domain)

    def linspace(self, n=100, domain=None):
        """``n`` evenly spaced points of the domain, and the values there."""
        domain = self.domain if domain is None else domain
        x = linspace(domain[0], domain[1], n)
        return x, self(x)

    @classmethod
    def fit(cls, x, y, deg, domain=None, rcond=None, full=False, w=None, window=None, symbol="x"):
        """The least-squares series through ``(x, y)`` of the degree ``deg``, or of the terms in the list ``deg``.

        The domain is the range of ``x`` by default, and that of the class for ``[]``. With ``full``, also
        ``[residuals, rank, singular values, rcond]``."""
        if domain is None:
            domain = pu.getdomain(x)
            if domain[0] == domain[1]:
                domain += _n._asarray([-1, 1])
        elif isinstance(domain, list) and not domain:
            domain = cls.domain
        window = cls.window if window is None else window
        res = cls._fit(pu.mapdomain(x, domain, window), y, deg, w=w, rcond=rcond, full=full)
        coef, *status = res if full else (res,)
        series = cls(coef, domain=domain, window=window, symbol=symbol)
        return (series, *status) if full else series

    @classmethod
    def fromroots(cls, roots, domain=[], window=None, symbol="x"):  # noqa: B006 (NumPy's signature)
        """The monic polynomial with these roots; the domain is their range for ``None``, that of the class for ``[]``."""
        [roots] = pu.as_series([roots], trim=False)
        if domain is None:
            domain = pu.getdomain(roots)
            if domain[0] == domain[1]:  # one root: a domain of no width maps nowhere
                domain[0] -= 1
                domain[1] += 1
        elif isinstance(domain, list) and not domain:
            domain = cls.domain
        window = cls.window if window is None else window
        off, scl = pu.mapparms(domain, window)
        return cls(cls._fromroots(off + scl * roots) / scl ** len(roots), domain, window, symbol)

    @classmethod
    def identity(cls, domain=None, window=None, symbol="x"):
        """The series ``p`` with ``p(x) == x``."""
        domain = cls.domain if domain is None else domain
        window = cls.window if window is None else window
        return cls(cls._line(*pu.mapparms(window, domain)), domain, window, symbol)

    @classmethod
    def basis(cls, deg, domain=None, window=None, symbol="x"):
        """The basis polynomial of the degree ``deg``."""
        n = int(deg)
        if n != deg or n < 0:
            raise ValueError("deg must be non-negative integer")
        return cls([0] * n + [1], cls.domain if domain is None else domain, cls.window if window is None else window, symbol)

    @classmethod
    def cast(cls, series, domain=None, window=None):
        """``series``, of any class, as a series of this one."""
        return series.convert(cls.domain if domain is None else domain, cls, cls.window if window is None else window)
