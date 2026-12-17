"""Numerical helpers (expected values checked against NumPy 2.x)."""

import pytest

import numers as nr

NAN, INF = float("nan"), float("inf")


def test_comparisons_and_elementwise():
    assert nr.isclose([1, 2], [1, 2.1]).tolist() == [True, False] and nr.allclose([1, 2], [1, 2.0000001])
    assert nr.array_equal([1, NAN], [1, NAN], equal_nan=True) and nr.array_equiv([1, 2], [[1, 2], [1, 2]])
    assert nr.isposinf([INF, -INF, 1]).tolist() == [True, False, False] and nr.isneginf([INF, -INF]).tolist() == [False, True]
    assert nr.fix([-1.5, 2.5]).tolist() == [-1.0, 2.0] and nr.sinc([0, 0.5]).tolist() == pytest.approx([1.0, 0.6366197723675814])
    assert nr.i0([0.0, 1.0]).tolist() == pytest.approx([1.0, 1.2660658777520082])
    assert nr.iscomplex([1, 1j]).tolist() == [False, True] and nr.isreal([1, 1j]).tolist() == [True, False]
    assert nr.sort_complex([3, 1 + 1j, 1]).tolist() == [1, 1 + 1j, 3] and nr.angle([1j, -1], deg=True).tolist() == [90.0, 180.0]
    assert nr.real([1 + 2j]).tolist() == [1.0] and nr.imag([1 + 2j]).tolist() == [2.0]
    assert nr.iscomplexobj([1j]) and nr.isrealobj([1]) and nr.real_if_close([1 + 1e-15j]).dtype == nr.float64
    assert nr.nan_to_num([NAN, INF, -INF]).tolist() == [0.0, 1.7976931348623157e308, -1.7976931348623157e308]
    assert nr.nan_to_num([NAN], nan=5).tolist() == [5.0]


def test_differences_and_integrals():
    assert nr.unwrap([0, 6.5, 13]).tolist() == pytest.approx([0.0, 0.21681469282041377, 0.43362938564082754])
    assert nr.diff([1, 4, 9, 16]).tolist() == [3, 5, 7] and nr.diff([[1, 2], [5, 9]], axis=0).tolist() == [[4, 7]]
    assert nr.diff([1, 4, 9], n=2).tolist() == [2] and nr.diff([1, 2], prepend=0).tolist() == [1, 1]
    assert nr.ediff1d([1, 2, 4], to_begin=[0]).tolist() == [0, 1, 2]
    assert nr.gradient([1.0, 2, 4, 7]).tolist() == [1.0, 1.5, 2.5, 3.0]
    gy, gx = nr.gradient([[1.0, 2], [4, 8]])
    assert gy.tolist() == [[3.0, 6.0], [3.0, 6.0]] and gx.tolist() == [[1.0, 1.0], [4.0, 4.0]]
    assert nr.gradient([1.0, 2, 4], 2.0).tolist() == [0.5, 0.75, 1.0]
    assert nr.trapezoid([1, 2, 3]) == 4.0 and nr.trapezoid([1, 2, 3], x=[0, 1, 3]) == 6.5


def test_convolution_interp_cov():
    assert nr.convolve([1, 2, 3], [0, 1, 0.5]).tolist() == [0.0, 1.0, 2.5, 4.0, 1.5]
    assert nr.convolve([1, 2, 3], [0, 1, 0.5], "same").tolist() == [1.0, 2.5, 4.0]
    assert nr.correlate([1, 2, 3], [0, 1, 0.5]).tolist() == [3.5]
    assert nr.interp([0.5, 2.5], [0, 1, 2, 3], [0, 10, 20, 30]).tolist() == [5.0, 25.0]
    assert nr.cov([[0, 1, 2], [2, 1, 0]]).tolist() == [[1.0, -1.0], [-1.0, 1.0]]
    c = nr.cov([1, 2, 4], bias=True)
    assert isinstance(c, nr.Array) and c.ndim == 0 and float(c) == pytest.approx(1.5555555555555554)
    assert nr.corrcoef([[0, 1, 2], [2, 1, 5]])[0].tolist() == pytest.approx([1.0, 0.7205766921228921])
    assert nr.digitize([0.5, 1.5, 2.5], [0, 1, 2]).tolist() == [1, 2, 3]


def test_histograms():
    h, e = nr.histogram([1, 2, 1, 3], bins=3)
    assert h.tolist() == [2, 1, 1] and e.tolist() == pytest.approx([1.0, 1.6666666666666667, 2.3333333333333335, 3.0])
    assert nr.histogram([1, 2, 2, 3], bins=[0, 2, 4])[0].tolist() == [1, 3]
    assert nr.histogram_bin_edges([1, 2, 5], bins="auto").tolist() == pytest.approx([1.0, 2.333333333333333, 3.6666666666666665, 5.0])
    h, ex, ey = nr.histogram2d([1, 2, 3], [1, 1, 2], bins=2)
    assert h.tolist() == [[1.0, 0.0], [1.0, 1.0]] and ex.tolist() == [1.0, 2.0, 3.0]
    h, edges = nr.histogramdd(nr.array([[1, 1], [2, 2], [3, 1]]), bins=2)
    assert h.tolist() == [[1.0, 0.0], [1.0, 1.0]] and len(edges) == 2
