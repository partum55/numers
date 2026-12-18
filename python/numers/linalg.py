"""``numpy.linalg`` on the Rust core."""

from collections import namedtuple as _nt

from . import _numers as _n
from ._misc import _asarray
from ._numers import cond, lstsq as _lstsq, matrix_norm, matrix_power, matrix_rank, multi_dot, norm, tensorinv, \
    tensorsolve, vector_norm


class LinAlgError(ValueError):
    """A linear algebra error, such as a singular matrix."""


EigResult = _nt("EigResult", "eigenvalues eigenvectors")
EighResult = _nt("EighResult", "eigenvalues eigenvectors")
QRResult = _nt("QRResult", "Q R")
SlogdetResult = _nt("SlogdetResult", "sign logabsdet")
SVDResult = _nt("SVDResult", "U S Vh")


def solve(a, b):
    return _n._product("solve", a, b)


def inv(a):
    return _n._decomp("inv", a)


def det(a):
    return _n._decomp("det", a)


def slogdet(a):
    return SlogdetResult(*_n._decomp("slogdet", a))


def cholesky(a, /, *, upper=False):
    return _n._decomp("cholesky", a, upper)


def qr(a, mode="reduced"):
    if mode == "raw":
        return _n._decomp("qr_raw", a)
    if mode not in ("reduced", "complete", "r"):
        raise ValueError(f"Unrecognized mode '{mode}'")
    q, r = _n._decomp("qr", a, mode == "complete")
    return r if mode == "r" else QRResult(q, r)


def svd(a, full_matrices=True, compute_uv=True, hermitian=False):
    if not compute_uv:
        return _n._decomp("svdvals", a)
    return SVDResult(*_n._decomp("svd", a, full_matrices))


def svdvals(x, /):
    return _n._decomp("svdvals", x)


def eig(a):
    return EigResult(*_n._decomp("eig", a))


def eigvals(a):
    return _n._decomp("eigvals", a)


def _upper(UPLO):
    if UPLO.upper() not in ("L", "U"):
        raise ValueError("UPLO argument must be 'L' or 'U'")
    return UPLO.upper() == "U"


def eigh(a, UPLO="L"):
    return EighResult(*_n._decomp("eigh", a, _upper(UPLO)))


def eigvalsh(a, UPLO="L"):
    return _n._decomp("eigvalsh", a, _upper(UPLO))


def pinv(a, rcond=None, hermitian=False, *, rtol=None):
    if rcond is not None and rtol is not None:
        raise ValueError("`rtol` and `rcond` can't be both set.")
    return _n._decomp("pinv", a, hermitian, rcond if rtol is None else rtol)


def lstsq(a, b, rcond=None):
    return _lstsq(a, b, rcond)


def matmul(x1, x2, /):
    return _n._product("matmul", x1, x2)


def outer(x1, x2, /):
    x1, x2 = _asarray(x1), _asarray(x2)
    if x1.ndim != 1 or x2.ndim != 1:
        raise ValueError("Input arrays must be one-dimensional, but they are "
                         f"x1.ndim={x1.ndim} and x2.ndim={x2.ndim}.")
    return _n._product("outer", x1, x2)


def cross(x1, x2, /, *, axis=-1):
    return _n._cross(x1, x2, (axis,) * 3)


def vecdot(x1, x2, /, *, axis=-1):
    return _n._vecdot(x1, x2, axis)


def tensordot(x1, x2, /, *, axes=2):
    return _n.tensordot(x1, x2, axes)


def matrix_transpose(x, /):
    x = _n._asarray(x, None, None, None)
    if x.ndim < 2:
        raise ValueError(f"Input array must be at least 2-dimensional, but it is {x.ndim}")
    return x.mT


def trace(x, /, *, offset=0, dtype=None):
    return _n._asarray(x, None, None, None).trace(offset, -2, -1, dtype)


def diagonal(x, /, *, offset=0):
    return _n._asarray(x, None, None, None).diagonal(offset, -2, -1)


def __getattr__(name):
    raise AttributeError(f"numers.linalg.{name} is not implemented yet")
