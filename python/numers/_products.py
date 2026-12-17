"""Products: ``dot``, ``einsum``, ``tensordot``, ..."""

from . import _numers as _n
from ._numers import einsum, einsum_path, tensordot


def dot(a, b, out=None):
    return _n._product("dot", a, b, out)


def vdot(a, b, /):
    return _n._product("vdot", a, b)


def inner(a, b, /):
    return _n._product("inner", a, b)


def outer(a, b, out=None):
    return _n._product("outer", a, b, out)


def kron(a, b):
    return _n._product("kron", a, b)


def matvec(x1, x2, /):
    return _n._product("matvec", x1, x2)


def vecmat(x1, x2, /):
    return _n._product("vecmat", x1, x2)


def vecdot(x1, x2, /, *, axis=-1):
    return _n._vecdot(x1, x2, axis)


def cross(a, b, axisa=-1, axisb=-1, axisc=-1, axis=None):
    if axis is None and not axisa == axisb == axisc == -1:
        raise NotImplementedError("numers: cross takes axis= only (no axisa/axisb/axisc)")
    return _n._cross(a, b, -1 if axis is None else axis)
