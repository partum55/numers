"""``numpy.linalg`` on the Rust core."""

import warnings as _warnings
from collections import namedtuple as _nt

from . import _numers as _n
from ._missing import missing as _missing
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
    """The ``x`` with ``a @ x = b``, for a square ``a`` or a stack of them."""
    return _n._product("solve", a, b)


def inv(a):
    """The inverse of a square matrix, or of each in a stack."""
    return _n._decomp("inv", a)


def det(a):
    """The determinant of a square matrix, or of each in a stack."""
    return _n._decomp("det", a)


def slogdet(a):
    """The sign of the determinant and the logarithm of its absolute value, which do not overflow."""
    return SlogdetResult(*_n._decomp("slogdet", a))


def cholesky(a, /, *, upper=False):
    """The triangular factor of a Hermitian positive-definite matrix: the lower one, or the ``upper``."""
    return _n._decomp("cholesky", a, upper)


def qr(a, mode="reduced"):
    """The QR decomposition; ``mode`` is ``"reduced"``, ``"complete"``, ``"r"`` or ``"raw"``."""
    if mode in ("f", "full"):
        _warnings.warn("The 'full' option is deprecated in favor of 'reduced'.\nFor backward compatibility let "
                       "mode default.", DeprecationWarning, stacklevel=2)
        mode = "reduced"
    if mode in ("e", "economic"):
        _warnings.warn("The 'economic' option is deprecated.", DeprecationWarning, stacklevel=2)
        return _n._decomp("qr_raw", a)[0].swapaxes(-1, -2)
    if mode == "raw":
        return _n._decomp("qr_raw", a)
    if mode not in ("reduced", "complete", "r"):
        raise ValueError(f"Unrecognized mode '{mode}'")
    q, r = _n._decomp("qr", a, mode == "complete")
    return r if mode == "r" else QRResult(q, r)


def svd(a, full_matrices=True, compute_uv=True, hermitian=False):
    """The singular value decomposition ``u @ diag(s) @ vh``, or only ``s`` without ``compute_uv``."""
    if not compute_uv:
        return _n._decomp("svdvals", a)
    return SVDResult(*_n._decomp("svd", a, full_matrices))


def svdvals(x, /):
    """The singular values, largest first."""
    return _n._decomp("svdvals", x)


def eig(a):
    """The eigenvalues of a square matrix and its right eigenvectors, as columns."""
    return EigResult(*_n._decomp("eig", a))


def eigvals(a):
    """The eigenvalues of a square matrix, in no particular order."""
    return _n._decomp("eigvals", a)


def _upper(UPLO):
    if UPLO.upper() not in ("L", "U"):
        raise ValueError("UPLO argument must be 'L' or 'U'")
    return UPLO.upper() == "U"


def eigh(a, UPLO="L"):
    """``eig`` of a Hermitian matrix, read from its ``UPLO`` triangle, with ascending eigenvalues."""
    return EighResult(*_n._decomp("eigh", a, _upper(UPLO)))


def eigvalsh(a, UPLO="L"):
    """The ascending eigenvalues of a Hermitian matrix, read from its ``UPLO`` triangle."""
    return _n._decomp("eigvalsh", a, _upper(UPLO))


def pinv(a, rcond=None, hermitian=False, *, rtol=None):
    """The Moore-Penrose pseudo-inverse; singular values below ``rtol`` times the largest count as zero."""
    if rcond is not None and rtol is not None:
        raise ValueError("`rtol` and `rcond` can't be both set.")
    return _n._decomp("pinv", a, hermitian, rcond if rtol is None else rtol)


def lstsq(a, b, rcond=None):
    """The least-squares solution of ``a @ x = b``, the residuals, the rank of ``a`` and its singular values."""
    return _lstsq(a, b, rcond)


def matmul(x1, x2, /):
    """The matrix product, over stacks of matrices too."""
    return _n._product("matmul", x1, x2)


def outer(x1, x2, /):
    """The outer product of two vectors."""
    x1, x2 = _asarray(x1), _asarray(x2)
    if x1.ndim != 1 or x2.ndim != 1:
        raise ValueError("Input arrays must be one-dimensional, but they are "
                         f"x1.ndim={x1.ndim} and x2.ndim={x2.ndim}.")
    return _n._product("outer", x1, x2)


def cross(x1, x2, /, *, axis=-1):
    """The cross product of the 3-element vectors along ``axis``."""
    return _n._cross(x1, x2, (axis,) * 3)


def vecdot(x1, x2, /, *, axis=-1):
    """The dot product of the vectors along ``axis``, the first conjugated."""
    return _n._vecdot(x1, x2, axis)


def tensordot(x1, x2, /, *, axes=2):
    """The sum of products over ``axes``: how many, or which of each array."""
    return _n.tensordot(x1, x2, axes)


def matrix_transpose(x, /):
    """Swaps the last two axes."""
    x = _n._asarray(x, None, None, None)
    if x.ndim < 2:
        raise ValueError(f"Input array must be at least 2-dimensional, but it is {x.ndim}")
    return x.mT


def trace(x, /, *, offset=0, dtype=None):
    """The sum along the diagonal of the last two axes."""
    return _n.Array.trace(_n._asarray(x, None, None, None), offset, -2, -1, dtype)


def diagonal(x, /, *, offset=0):
    """The diagonal of the last two axes."""
    return _n.Array.diagonal(_n._asarray(x, None, None, None), offset, -2, -1)


def __getattr__(name):
    raise _missing(__name__, name)
