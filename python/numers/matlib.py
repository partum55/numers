"""``numpy.matlib``: the numers namespace, with the functions that make arrays making matrices."""

import warnings as _warnings

from . import *
from . import _numers
from . import asanyarray as _asanyarray
from . import random as _random
from .matrixlib import _m, asmatrix, matrix  # noqa: F401

_warnings.warn("Importing from numers.matlib is deprecated. The matrix subclass is not the recommended way to "
               "represent matrices or deal with linear algebra (see "
               "https://docs.scipy.org/doc/numpy/user/numpy-for-matlab-users.html). Please adjust your code to use "
               "regular ndarray.", PendingDeprecationWarning, stacklevel=2)


def empty(shape, dtype=None, order="C"):
    """A new matrix, its elements not set.

    See https://numpy.org/doc/stable/reference/generated/numpy.matlib.empty.html"""
    return _m(_numers.empty(shape, dtype, order))


def zeros(shape, dtype=None, order="C"):
    """A matrix of zeros.

    See https://numpy.org/doc/stable/reference/generated/numpy.matlib.zeros.html"""
    return _m(_numers.zeros(shape, dtype, order))


def ones(shape, dtype=None, order="C"):
    """A matrix of ones.

    See https://numpy.org/doc/stable/reference/generated/numpy.matlib.ones.html"""
    return _m(_numers.ones(shape, dtype, order))


def identity(n, dtype=None):
    """The ``n`` x ``n`` identity matrix.

    See https://numpy.org/doc/stable/reference/generated/numpy.matlib.identity.html"""
    return _m(_numers.identity(n, dtype))


def eye(n, M=None, k=0, dtype=float, order="C"):
    """A matrix with ones on its ``k``-th diagonal.

    See https://numpy.org/doc/stable/reference/generated/numpy.matlib.eye.html"""
    return asmatrix(_numers.eye(n, M, k, dtype, order))


def rand(*args):
    """A matrix of uniform random numbers in ``[0, 1)``, of the shape given as integers or one tuple.

    See https://numpy.org/doc/stable/reference/generated/numpy.matlib.rand.html"""
    return asmatrix(_random.rand(*(args[0] if isinstance(args[0], tuple) else args)))


def randn(*args):
    """A matrix of standard normal random numbers, of the shape given as integers or one tuple.

    See https://numpy.org/doc/stable/reference/generated/numpy.matlib.randn.html"""
    return asmatrix(_random.randn(*(args[0] if isinstance(args[0], tuple) else args)))


def repmat(a, m, n):
    """``a`` (at most 2-D) repeated ``m`` times down and ``n`` times across.

    See https://numpy.org/doc/stable/reference/generated/numpy.matlib.repmat.html"""
    a = _asanyarray(a)
    rows, columns = (1,) * (2 - a.ndim) + a.shape
    out = a.reshape(1, a.size).repeat(m, 0).reshape(rows * m, columns).repeat(n, 0)
    return out.reshape(rows * m, columns * n)


__all__ = [n for n in dir() if not n.startswith("_")]
