"""numers.fft (expected values checked against NumPy 2.x)."""

import numers as nr
import numpy as np
import pytest

F = nr.fft


def close(a, b):
    a = nr.asarray(a).ravel().tolist()
    assert a == pytest.approx(list(b), abs=1e-12)


def test_one_dimensional():
    close(F.fft([1, 2, 3], n=4), [6, -2 - 2j, 2, -2 + 2j])
    close(F.ifft(F.fft(nr.arange(8.0))).real, range(8))
    close(F.rfft(nr.arange(4.0)), [6, -2 + 2j, -2])
    close(F.irfft(F.rfft(nr.arange(8.0))), range(8))
    close(F.hfft([1, 2, 3]), [8, -2, 0, -2])
    close(F.fft([1.0, 1.0], norm="ortho"), [2 ** 0.5, 0])
    assert F.fft(nr.array([1, 2], dtype="float32")).dtype == nr.complex64
    with pytest.raises(ValueError, match="Invalid number of FFT data points"):
        F.fft([1, 2], n=0)
    with pytest.raises(ValueError, match="Invalid norm value"):
        F.fft([1, 2], norm="x")


def test_multi_dimensional_and_helpers():
    close(F.fft2(nr.arange(4.0).reshape(2, 2)), [6, -2, -4, 0])
    close(F.rfft2(nr.arange(4.0).reshape(2, 2)), [6, -2, -4, 0])
    close(F.irfftn(F.rfftn(nr.arange(4.0).reshape(2, 2))), range(4))
    close(F.ifftn(nr.arange(8.0).reshape(2, 2, 2)).real, [3.5, -0.5, -1, 0, -2, 0, 0, 0])
    assert F.fftfreq(4).tolist() == [0.0, 0.25, -0.5, -0.25] and F.rfftfreq(5, 0.5).tolist() == [0.0, 0.4, 0.8]
    assert F.fftshift(nr.arange(5)).tolist() == [3, 4, 0, 1, 2]
    assert F.ifftshift(nr.arange(6).reshape(2, 3), axes=1).tolist() == [[1, 2, 0], [4, 5, 3]]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_every_length_cut_and_padded(dtype):
    rng = np.random.default_rng(0)
    for m in (1, 2, 7, 16, 33):
        a = rng.normal(size=(2, m)).astype(dtype)
        for n in [*range(1, 45), 64, 121, 128, 250, 1000, 1001, 1024]:
            for f in ("fft", "ifft", "rfft", "ihfft", "irfft", "hfft"):
                x, y = np.asarray(getattr(F, f)(nr.array(a), n)), getattr(np.fft, f)(a, n)
                assert x.dtype == y.dtype
                np.testing.assert_allclose(x, y, rtol=0, atol=(1e-5 if dtype == "float32" else 1e-14) * n)
