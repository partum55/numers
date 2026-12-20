"""``numpy.fft`` on the Rust core."""

from . import _numers as _n
from ._array_api import _check_device
from ._missing import missing as _missing


def fft(a, n=None, axis=-1, norm=None, out=None):
    """The discrete Fourier transform along ``axis``, cut or padded to ``n`` points."""
    return _n._fft1("fft", a, n, axis, norm, out)


def ifft(a, n=None, axis=-1, norm=None, out=None):
    """The inverse of ``fft``."""
    return _n._fft1("ifft", a, n, axis, norm, out)


def rfft(a, n=None, axis=-1, norm=None, out=None):
    """The transform of real input: only the ``n // 2 + 1`` non-negative frequencies."""
    return _n._fft1("rfft", a, n, axis, norm, out)


def irfft(a, n=None, axis=-1, norm=None, out=None):
    """The inverse of ``rfft``: ``n`` real points, by default an even number."""
    return _n._fft1("irfft", a, n, axis, norm, out)


def hfft(a, n=None, axis=-1, norm=None, out=None):
    """The real transform of a signal with Hermitian symmetry, of which ``a`` is the first half."""
    return _n._fft1("hfft", a, n, axis, norm, out)


def ihfft(a, n=None, axis=-1, norm=None, out=None):
    """The inverse of ``hfft``."""
    return _n._fft1("ihfft", a, n, axis, norm, out)


def fft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """``fftn`` over two axes, by default the last two."""
    return _n._fftn("fft2", a, s, axes, norm, out)


def ifft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """The inverse of ``fft2``."""
    return _n._fftn("ifft2", a, s, axes, norm, out)


def rfft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """``rfftn`` over two axes, by default the last two."""
    return _n._fftn("rfft2", a, s, axes, norm, out)


def irfft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """The inverse of ``rfft2``."""
    return _n._fftn("irfft2", a, s, axes, norm, out)


def fftn(a, s=None, axes=None, norm=None, out=None):
    """The transform over several axes, by default all, cut or padded to the lengths ``s``."""
    return _n._fftn("fftn", a, s, axes, norm, out)


def ifftn(a, s=None, axes=None, norm=None, out=None):
    """The inverse of ``fftn``."""
    return _n._fftn("ifftn", a, s, axes, norm, out)


def rfftn(a, s=None, axes=None, norm=None, out=None):
    """``fftn`` of real input: the last axis keeps only its non-negative frequencies."""
    return _n._fftn("rfftn", a, s, axes, norm, out)


def irfftn(a, s=None, axes=None, norm=None, out=None):
    """The inverse of ``rfftn``."""
    return _n._fftn("irfftn", a, s, axes, norm, out)


def fftfreq(n, d=1.0, device=None, *, dtype=None):
    """The frequency of each output of an ``n``-point ``fft`` of samples ``d`` apart."""
    _check_device(device)
    out = _n._fftfreq(n, d)
    return out if dtype is None else out.astype(dtype, copy=False)


def rfftfreq(n, d=1.0, device=None, *, dtype=None):
    """The frequency of each output of an ``n``-point ``rfft`` of samples ``d`` apart."""
    _check_device(device)
    out = _n._fftfreq(n, d, True)
    return out if dtype is None else out.astype(dtype, copy=False)


def fftshift(x, axes=None):
    """Moves the zero frequency to the middle of ``axes``, by default of all."""
    return _n._fftshift(x, axes)


def ifftshift(x, axes=None):
    """The inverse of ``fftshift``."""
    return _n._fftshift(x, axes, True)


def __getattr__(name):
    raise _missing(__name__, name)
