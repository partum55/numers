"""``numpy.fft`` on the Rust core."""

from . import _numers as _n


def fft(a, n=None, axis=-1, norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fft1("fft", a, n, axis, norm)


def ifft(a, n=None, axis=-1, norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fft1("ifft", a, n, axis, norm)


def rfft(a, n=None, axis=-1, norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fft1("rfft", a, n, axis, norm)


def irfft(a, n=None, axis=-1, norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fft1("irfft", a, n, axis, norm)


def hfft(a, n=None, axis=-1, norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fft1("hfft", a, n, axis, norm)


def ihfft(a, n=None, axis=-1, norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fft1("ihfft", a, n, axis, norm)

def fft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fftn("fft2", a, s, axes, norm)


def ifft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fftn("ifft2", a, s, axes, norm)


def rfft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fftn("rfft2", a, s, axes, norm)


def irfft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fftn("irfft2", a, s, axes, norm)


def fftn(a, s=None, axes=None, norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fftn("fftn", a, s, axes, norm)


def ifftn(a, s=None, axes=None, norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fftn("ifftn", a, s, axes, norm)


def rfftn(a, s=None, axes=None, norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fftn("rfftn", a, s, axes, norm)


def irfftn(a, s=None, axes=None, norm=None, out=None):
    if out is not None:
        raise NotImplementedError("numers: fft functions take no out=")
    return _n._fftn("irfftn", a, s, axes, norm)


def fftfreq(n, d=1.0, device=None):
    return _n._fftfreq(n, d)


def rfftfreq(n, d=1.0, device=None):
    return _n._fftfreq(n, d, True)


def fftshift(x, axes=None):
    return _n._fftshift(x, axes)


def ifftshift(x, axes=None):
    return _n._fftshift(x, axes, True)


def __getattr__(name):
    raise AttributeError(f"numers.fft.{name} is not implemented yet")
