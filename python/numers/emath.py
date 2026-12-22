"""``numpy.emath``: ``sqrt``, ``log`` and others that give complex results outside their real domain."""

from ._numers import _scimath

__all__ = ["arccos", "arcsin", "arctanh", "log", "log2", "log10", "logn", "power", "sqrt"]


def sqrt(x):
    """The square root, complex if an element is negative.

    See https://numpy.org/doc/stable/reference/generated/numpy.emath.sqrt.html"""
    return _scimath("sqrt", x)


def log(x):
    """The natural logarithm, complex if an element is negative.

    See https://numpy.org/doc/stable/reference/generated/numpy.emath.log.html"""
    return _scimath("log", x)


def log2(x):
    """The logarithm to base 2, complex if an element is negative.

    See https://numpy.org/doc/stable/reference/generated/numpy.emath.log2.html"""
    return _scimath("log2", x)


def log10(x):
    """The logarithm to base 10, complex if an element is negative.

    See https://numpy.org/doc/stable/reference/generated/numpy.emath.log10.html"""
    return _scimath("log10", x)


def logn(n, x):
    """The logarithm of ``x`` to base ``n``, complex if an element of either is negative.

    See https://numpy.org/doc/stable/reference/generated/numpy.emath.logn.html"""
    return _scimath("logn", n, x)


def power(x, p):
    """``x`` to the power ``p``, complex if an element of ``x`` is negative.

    See https://numpy.org/doc/stable/reference/generated/numpy.emath.power.html"""
    return _scimath("power", x, p)


def arccos(x):
    """The inverse cosine, complex if an element is beyond [-1, 1].

    See https://numpy.org/doc/stable/reference/generated/numpy.emath.arccos.html"""
    return _scimath("arccos", x)


def arcsin(x):
    """The inverse sine, complex if an element is beyond [-1, 1].

    See https://numpy.org/doc/stable/reference/generated/numpy.emath.arcsin.html"""
    return _scimath("arcsin", x)


def arctanh(x):
    """The inverse hyperbolic tangent, complex if an element is beyond [-1, 1].

    See https://numpy.org/doc/stable/reference/generated/numpy.emath.arctanh.html"""
    return _scimath("arctanh", x)
