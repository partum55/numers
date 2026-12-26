"""``numpy.strings`` on the Rust core: Python's ``str`` and ``bytes`` methods on ``str_`` and
``bytes_`` arrays, element by element."""

import functools as _functools
import sys as _sys

from . import _numers as _n
from ._interop import _overridable

_ufuncs = _n._ufuncs()
add = _ufuncs["add"]
equal = _ufuncs["equal"]
not_equal = _ufuncs["not_equal"]
less = _ufuncs["less"]
less_equal = _ufuncs["less_equal"]
greater = _ufuncs["greater"]
greater_equal = _ufuncs["greater_equal"]
del _ufuncs

_MAX = _sys.maxsize
_NO_VALUE = object()


def _out(r, out):
    """``r``, written into ``out`` if one is given (the ``out=`` of NumPy's string ufuncs)."""
    if out is None:
        return r
    _n.copyto(out, r)
    return out


def isalpha(x, /, out=None):
    """Whether each string is all letters and not empty."""
    return _out(_n._strings("isalpha", x), out)


def isdigit(x, /, out=None):
    """Whether each string is all digits and not empty."""
    return _out(_n._strings("isdigit", x), out)


def isdecimal(x, /, out=None):
    """Whether each ``str_`` is all decimal characters and not empty."""
    return _out(_n._strings("isdecimal", x), out)


def isnumeric(x, /, out=None):
    """Whether each ``str_`` is all numeric characters and not empty."""
    return _out(_n._strings("isnumeric", x), out)


def isspace(x, /, out=None):
    """Whether each string is all whitespace and not empty."""
    return _out(_n._strings("isspace", x), out)


def isalnum(x, /, out=None):
    """Whether each string is all letters and digits and not empty."""
    return _out(_n._strings("isalnum", x), out)


def islower(x, /, out=None):
    """Whether each string has cased characters, all lower case."""
    return _out(_n._strings("islower", x), out)


def isupper(x, /, out=None):
    """Whether each string has cased characters, all upper case."""
    return _out(_n._strings("isupper", x), out)


def istitle(x, /, out=None):
    """Whether each string is title case: words start upper case and go on lower case."""
    return _out(_n._strings("istitle", x), out)


def str_len(x, /, out=None):
    """The number of characters of each string."""
    return _out(_n._strings("str_len", x), out)


def upper(a):
    """Each string in upper case."""
    return _n._strings("upper", a)


def lower(a):
    """Each string in lower case."""
    return _n._strings("lower", a)


def swapcase(a):
    """Each string with upper case made lower and lower case upper."""
    return _n._strings("swapcase", a)


def capitalize(a):
    """Each string with its first character in title case and the rest lower case."""
    return _n._strings("capitalize", a)


def title(a):
    """Each string with its words starting in title case, the rest lower case."""
    return _n._strings("title", a)


def find(a, sub, start=0, end=None):
    """The lowest index of ``sub`` in each ``a[start:end]``, -1 where there is none."""
    return _n._strings("find", a, sub, start, _MAX if end is None else end)


def rfind(a, sub, start=0, end=None):
    """The highest index of ``sub`` in each ``a[start:end]``, -1 where there is none."""
    return _n._strings("rfind", a, sub, start, _MAX if end is None else end)


def index(a, sub, start=0, end=None):
    """``find`` that raises ``ValueError`` where there is no ``sub``."""
    return _n._strings("index", a, sub, start, _MAX if end is None else end)


def rindex(a, sub, start=0, end=None):
    """``rfind`` that raises ``ValueError`` where there is no ``sub``."""
    return _n._strings("rindex", a, sub, start, _MAX if end is None else end)


def count(a, sub, start=0, end=None):
    """How many times ``sub`` is in each ``a[start:end]``, not overlapping."""
    return _n._strings("count", a, sub, start, _MAX if end is None else end)


def startswith(a, prefix, start=0, end=None):
    """Whether each ``a[start:end]`` starts with ``prefix``."""
    return _n._strings("startswith", a, prefix, start, _MAX if end is None else end)


def endswith(a, suffix, start=0, end=None):
    """Whether each ``a[start:end]`` ends with ``suffix``."""
    return _n._strings("endswith", a, suffix, start, _MAX if end is None else end)


def strip(a, chars=None):
    """Each string without the characters of ``chars`` (whitespace by default) at its ends."""
    return _n._strings("strip", a, chars)


def lstrip(a, chars=None):
    """``strip`` at the start only."""
    return _n._strings("lstrip", a, chars)


def rstrip(a, chars=None):
    """``strip`` at the end only."""
    return _n._strings("rstrip", a, chars)


def replace(a, old, new, count=-1):
    """Each string with ``old`` replaced by ``new``, the first ``count`` times if it is not -1."""
    return _n._strings("replace", a, old, new, count)


def center(a, width, fillchar=" "):
    """Each string centred in ``width`` characters of ``fillchar``."""
    return _n._strings("center", a, width, fillchar)


def ljust(a, width, fillchar=" "):
    """Each string on the left of ``width`` characters of ``fillchar``."""
    return _n._strings("ljust", a, width, fillchar)


def rjust(a, width, fillchar=" "):
    """Each string on the right of ``width`` characters of ``fillchar``."""
    return _n._strings("rjust", a, width, fillchar)


def zfill(a, width):
    """Each string with zeros on the left to ``width`` characters, after its sign."""
    return _n._strings("zfill", a, width)


def partition(a, sep):
    """Three arrays: the part of each string before the first ``sep``, ``sep``, the part after."""
    return _n._strings("partition", a, sep)


def rpartition(a, sep):
    """``partition`` at the last ``sep``."""
    return _n._strings("rpartition", a, sep)


def multiply(a, i):
    """Each string ``i`` times; none where ``i`` is negative."""
    return _n._strings("multiply", a, i)


def expandtabs(a, tabsize=8):
    """Each string with its tabs as spaces to the next multiple of ``tabsize`` columns."""
    return _n._strings("expandtabs", a, tabsize)


def slice(a, start=None, stop=_NO_VALUE, step=None, /):
    """``s[start:stop:step]`` of each string; ``slice(a, n)`` is ``s[:n]``, as with ``slice``."""
    if stop is _NO_VALUE:
        start, stop = None, start
    return _n._strings("slice", a, start, stop, step)


def translate(a, table, deletechars=None):
    """Each string through ``table``: a ``str.maketrans`` dict for ``str_``, 256 bytes for
    ``bytes_`` (which then lose the bytes of ``deletechars``)."""
    return _n._strings("translate", a, table, deletechars)


def _coded(how, a, encoding, errors):
    """``encode`` or ``decode``: the core for utf-8, ascii and latin-1, Python's codecs for the rest."""
    # NumPy passes ``errors`` only with an ``encoding``.
    encoding, errors = encoding or "utf-8", (errors if encoding else None) or "strict"
    try:
        return _n._strings(how, a, encoding, errors)
    except NotImplementedError:
        from . import array, asarray
        a = asarray(a)
        done = [getattr(x, how)(encoding, errors) for x in a.ravel().tolist()]
        return array(done, "S" if how == "encode" else "U").reshape(a.shape)


def encode(a, encoding=None, errors=None):
    """``str_`` to ``bytes_`` in an encoding of Python, utf-8 by default."""
    return _coded("encode", a, encoding, errors)


def decode(a, encoding=None, errors=None):
    """``bytes_`` to ``str_`` from an encoding of Python, utf-8 by default."""
    return _coded("decode", a, encoding, errors)


def mod(a, values):
    """Each string as a ``%`` format of the matching value of ``values``."""
    return _n._strings("mod", a, values)


def _with_mask(f):
    """``f`` of the elements of ``a``, with its mask if it is a masked array."""
    @_functools.wraps(f)
    def g(a, *args, **kwargs):
        wrap = None if type(a) is _n.Array else getattr(a, "_numers_wrap", None)
        r = f(a, *args, **kwargs)
        return wrap(r) if wrap is not None and isinstance(r, _n.Array) else r
    return g


# As in NumPy, these give plain arrays.
_UNMASKED = {"upper", "lower", "swapcase", "capitalize", "title", "translate", "encode", "decode", "mod"}
# NumPy's functions, which hand a call to ``__array_function__``; the others are ufuncs there.
_FUNCTIONS = _UNMASKED | {"center", "expandtabs", "ljust", "multiply", "partition", "replace", "rjust",
                          "rpartition", "slice", "zfill"}
for _name, _f in list(globals().items()):
    if not _name.startswith("_") and not isinstance(_f, type(add)):
        _f = _f if _name in _UNMASKED else _with_mask(_f)
        globals()[_name] = _overridable(_f, "__array_function__" if _name in _FUNCTIONS else "__array_ufunc__")


def __getattr__(name):
    raise AttributeError(f"numers.strings.{name} is not implemented yet")
