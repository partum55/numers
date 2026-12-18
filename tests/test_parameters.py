"""Parameters added after rc1 (stable=, descending=, out=, dtype=, casting=, weights=, ndmax=...), compared with NumPy."""

import itertools
import warnings

import pytest

import numers as nr
from test_tricks import check

np = pytest.importorskip("numpy")

DATA = {
    "f8": lambda xp: xp.array([3, xp.nan, 1, 3, xp.inf, 1, -xp.inf, xp.nan, 0, -2.5, 7, 7]).reshape(3, 4),
    "f2": lambda xp: xp.array([3, 1, 1, 3, 0, xp.nan, 5, 2], dtype="f2").reshape(2, 4),
    "i1": lambda xp: xp.array([3, 1, -128, 3, 127, 1, 0, 2], dtype="i1").reshape(2, 4),
    "?": lambda xp: xp.array([[True, False, True], [False, False, True]]),
    "D": lambda xp: xp.array([1 + 1j, complex(xp.nan, 1), complex(1, xp.nan), 2, complex(2, xp.nan), 1 + 1j,
                              complex(xp.nan, 2), complex(xp.nan, xp.nan)]).reshape(2, 4)}


@pytest.mark.parametrize("dtype", DATA)
@pytest.mark.parametrize("axis", [0, 1, -1, None])
def test_descending_sorts(dtype, axis):
    for how in ("descending=True", "descending=True, stable=True", "stable=True", "descending=False", "stable=False"):
        check(f"xp.sort(a, axis={axis}, {how})", a=DATA[dtype])
        if "stable=True" in how:
            check(f"xp.argsort(a, axis={axis}, {how})", a=DATA[dtype])


@pytest.mark.parametrize("args", [
    "kind='stable', stable=True", "kind='quicksort', stable=False", "kind='stable', descending=False", "kind='x', stable=True", "kind='quick'", "kind='MERGE'", "kind=''",
    "order='x', stable=True", "stable=None, kind='heapsort'", "stable='x'", "descending=1", "descending=None"])
def test_sort_arguments(args):
    for call in (f"xp.sort([3, 1], {args})", f"xp.argsort([3, 1], {args})", f"a = xp.array([3, 1]); a.sort({args})",
                 f"xp.array([3, 1]).argsort({args})"):
        check(call)


def test_long_stable_descending():
    values = [i * 7919 % 13 for i in range(500)]
    check("xp.argsort(a, stable=True, descending=True)", a=lambda xp: xp.array(values))
    check("xp.sort(a, descending=True)", a=lambda xp: xp.array(values, dtype="f4"))


JOINS = [
    "xp.concatenate([[1], [2.]], dtype='i4')", "xp.concatenate([[1], [2.]], dtype='i4', casting='unsafe')",
    "xp.concatenate([[1], [2]], out=xp.zeros(2, 'f4'))", "xp.concatenate([[1], [2]], out=xp.zeros(3))",
    "xp.concatenate([[1], [2]], out=xp.zeros(2), dtype=float)", "xp.concatenate([[1.], [2]], out=xp.zeros(2, int))",
    "xp.concatenate([[1], [2]], out='x')", "xp.concatenate([[1], [2]], casting='x')", "xp.concatenate([[1j], [2]], dtype=float)",
    "xp.concatenate([])", "xp.stack([])", "xp.vstack([])", "xp.stack([[1], [1, 2]])", "xp.concatenate([1, 2])",
    "xp.stack([[1], [2]], out=xp.zeros((2, 1)), dtype=float)", "xp.stack([[1], [2]], out=xp.zeros((1, 2)))",
    "xp.stack([[1], [2]], dtype='f4')", "xp.stack([[1, 2], [3, 4]], axis=1, out=xp.zeros((2, 2)))", "xp.stack([1, 2, 3])",
    "xp.hstack([[1], [[2]]])", "xp.vstack([[1, 2], [1]])", "xp.hstack([[[1], [2]], [[1]]])", "xp.concatenate([[1], [[2]]])",
    "xp.concatenate([xp.ones((1, 2, 3)), xp.ones((2, 2, 3))], axis=-1)", "xp.concatenate([[1], [2]], 3)",
    "xp.concatenate([xp.array([2**63 + 1], 'u8'), xp.array([1], 'i1')], dtype='u8', casting='unsafe')",
    "xp.vstack(([1, 2], [3, 4]), dtype='f4', casting='safe')", "xp.hstack(([1, 2], [3, 4]), dtype='f4')",
    "xp.vstack(a for a in [[1], [2]])", "xp.hstack(a for a in [[1], [2]])", "xp.stack(a for a in [[1], [2]])",
    "xp.concatenate([[[1]], [[2]]], axis=None, out=xp.zeros(2))", "xp.concatenate([xp.ones((0, 2)), xp.ones((1, 2))], dtype='i1', casting='unsafe')"]


@pytest.mark.parametrize("code", JOINS)
def test_joins(code):
    check(code)


def test_join_into_its_own_input():
    a = nr.arange(6)
    nr.concatenate([a[3:], a[:3]], out=a)  # NumPy reads elements it has already overwritten
    assert a.tolist() == [3, 4, 5, 0, 1, 2]
    out = nr.zeros(4)
    assert nr.concatenate(([1, 2], [3, 4]), 0, out) is out and nr.stack(([1, 2], [3, 4]), out=nr.zeros((2, 2))).sum() == 10


METHODS = ["inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf", "hazen", "weibull",
           "linear", "median_unbiased", "normal_unbiased", "lower", "higher", "midpoint", "nearest"]
QS = [0, 0.1, 0.25, 0.3, 1 / 3, 0.5, 0.65, 0.75, 0.9, 1]


def close(ours, theirs):
    assert (ours.shape, ours.dtype.name) == (theirs.shape, theirs.dtype.name)
    np.testing.assert_allclose(np.asarray(nr.asarray(ours)), theirs, rtol=1e-3 if theirs.dtype == "f2" else 1e-6 if theirs.dtype == "f4" else 1e-14)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dtype", ["f8", "f4", "f2", "i8", "u1"])
def test_quantile_methods(method, dtype):
    rng = np.random.default_rng(3)
    for n in (1, 2, 3, 4, 7, 10):
        a = rng.integers(0, 50, (n, 3)).astype(dtype)
        for q in (QS, np.array(QS), np.array(QS, "f4"), np.float64(0.3), 0.3, 1):
            close(nr.quantile(nr.array(a), q if not isinstance(q, np.ndarray) else nr.array(q), axis=0, method=method),
                  np.quantile(a, q, axis=0, method=method))
        close(nr.percentile(a, [10, 30, 100], method=method), np.percentile(a, [10, 30, 100], method=method))
        close(nr.percentile(a, 37.5, method=method), np.percentile(a, 37.5, method=method))


@pytest.mark.parametrize("method", METHODS)
def test_nanquantile_methods(method):
    a = np.arange(24.).reshape(4, 6) % 7
    a[0, 1:] = a[2, 3] = a[:, 5] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for axis, keepdims in itertools.product((0, 1, None, (0, 1)), (False, True)):
            close(nr.nanquantile(a, QS, axis=axis, method=method, keepdims=keepdims),
                  np.nanquantile(a, QS, axis=axis, method=method, keepdims=keepdims))
        close(nr.quantile(a, [.2, .6], axis=0, method=method), np.quantile(a, [.2, .6], axis=0, method=method))
    with pytest.warns(RuntimeWarning, match="All-NaN slice"):
        assert nr.isnan(nr.nanpercentile([nr.nan, nr.nan], 50, method=method))


def test_quantile_axes_and_weights():
    rng = np.random.default_rng(5)
    a, w = rng.integers(0, 9, (3, 4, 5)) * 1.0, rng.integers(0, 4, (3, 4, 5)) + 0.0
    w[0] += 1
    for axis in (0, 1, -1, (0, 2), (2, 0), (0, 1, 2), None, ()):
        for keepdims in (False, True):
            close(nr.quantile(a, QS, axis=axis, keepdims=keepdims), np.quantile(a, QS, axis=axis, keepdims=keepdims))
            if axis == ():
                continue
            close(nr.quantile(a, QS, axis=axis, weights=w + 1, method="inverted_cdf", keepdims=keepdims),
                  np.quantile(a, QS, axis=axis, weights=w + 1, method="inverted_cdf", keepdims=keepdims))
        if isinstance(axis, tuple) and len(axis) == 2:
            part = rng.random([a.shape[i] for i in axis])
            close(nr.percentile(a, [20, 80], axis=axis, weights=part, method="inverted_cdf"),
                  np.percentile(a, [20, 80], axis=axis, weights=part, method="inverted_cdf"))
    a[0, 0, 0] = np.nan
    for f in ("quantile", "nanquantile"):  # NumPy's nanquantile fails on 1-d weights here
        full = np.broadcast_to(np.array([1, 0, 2]).reshape(3, 1, 1), a.shape)
        close(getattr(nr, f)(a, QS, axis=0, weights=[1, 0, 2], method="inverted_cdf"),
              getattr(np, f)(a, QS, axis=0, weights=full, method="inverted_cdf"))


@pytest.mark.parametrize("code", [
    "xp.quantile([1, 2, 3], .5, weights=[1, 1, 1])", "xp.quantile([1, 2, 3], [0, 1], weights=[0, 1, 4], method='inverted_cdf')",
    "xp.quantile([1, 2, 3], .5, weights=[0, 0, 0], method='inverted_cdf')", "xp.quantile([1, 2, 3], .5, weights=[1, -1, 0], method='inverted_cdf')",
    "xp.quantile([1, 2, 3], .5, weights=[1, 1], method='inverted_cdf')", "xp.quantile([1, 2, 3], .5, weights=[1, 1], axis=0, method='inverted_cdf')",
    "xp.quantile([1, 2, 3], .5, weights=[1, xp.nan, 1], method='inverted_cdf')", "xp.quantile([], .5)", "xp.quantile(xp.ones((0, 3)), .5, axis=1)",
    "xp.quantile([1, 2], [])", "xp.quantile([False, True, True], xp.array([False, True]))", "xp.quantile([1, 2, 4], [0, 1])", "xp.quantile([True, False], .5)", "xp.quantile([True, False], .5, method='inverted_cdf')", "xp.quantile([1j], .5)",
    "xp.quantile([1, 2], 1.5)", "xp.percentile([1, 2], 150)", "xp.quantile([1, 2], xp.nan)", "xp.quantile([1, 2], .5, method='x')",
    "xp.quantile([1, 2], [[[.5]]])", "xp.quantile([1, 2], [[.5, .2]])", "xp.quantile([1, 2], .5, interpolation='lower')",
    "xp.quantile(xp.ones(3), .5, axis=1)", "xp.quantile(xp.ones((3, 3)), .5, axis=(0, 0))", "xp.quantile([1, 2], .5, out=xp.zeros(()))",
    "xp.quantile([1, 2], .5, out=xp.zeros(2))", "xp.quantile([1, 2], .5, out=xp.zeros((), int), method='lower')",
    "xp.quantile([1, 2], .5, keepdims=True, out=xp.zeros(1))", "xp.quantile([1, 2], .5, out='x')",
    "xp.quantile([1, 2, 3, 4], .5, weights=[1, 1, 1, 1], method='inverted_cdf', out=xp.zeros(2))", "xp.nanpercentile([1, 2], 150)",
    "xp.percentile([[1, 2], [3, 4]], [50, 25], axis=0, out=xp.zeros((2, 2), 'f4'))", "xp.median([1, 2], out=xp.zeros(()))",
    "xp.nanmedian([[1, xp.nan], [3, 4]], axis=1, out=xp.zeros(2))"])
def test_quantile_arguments(code):
    check(code)


def test_quantile_out_dtype():
    with pytest.raises(TypeError, match="Cannot cast ufunc 'add' output"):
        nr.quantile([1, 2], .5, out=nr.zeros((), int))
    out = nr.zeros(2)
    assert nr.quantile([1, 2, 3], [.5, 1], out=out) is out and out.tolist() == [2, 3]


KINDS = ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft", "fft2", "ifft2", "rfft2", "irfft2", "fftn", "ifftn", "rfftn", "irfftn"]


@pytest.mark.parametrize("kind", KINDS)
def test_fft_out(kind):
    f = getattr(nr.fft, kind)
    a = nr.arange(24.).reshape(4, 6)
    want = f(a)
    out = nr.empty_like(want)
    assert f(a, out=out) is out and out.tolist() == want.tolist()
    single = nr.empty_like(want, "F" if want.dtype.kind == "c" else "f4", order="F")
    assert f(a, out=(single,)) is single and nr.allclose(single, want, atol=1e-5)
    with pytest.raises(TypeError, match="must be of ArrayType"):
        f(a, out="")
    with pytest.raises(ValueError, match="has wrong shape"):
        f(a, out=nr.zeros((4, 1, 6), "D"))
    if want.dtype.kind == "c":
        with pytest.raises(TypeError, match="Cannot cast"):
            f(a, out=nr.zeros(want.shape))


def test_fft_in_place():
    a = nr.arange(12.).reshape(3, 4) + 0j
    want = nr.fft.fft(a, axis=0)
    assert nr.fft.fft(a, axis=0, out=a) is a and a.tolist() == want.tolist()


@pytest.mark.parametrize("code", [
    "xp.frexp(3., out=(None, None))", "xp.frexp([3.], out=(xp.zeros(1),))", "xp.frexp([3.], out=xp.zeros(1))",
    "xp.frexp([3.], xp.zeros(1), xp.zeros(1, 'i8'))", "xp.frexp([3.], xp.zeros(1), xp.zeros(1, 'i2'))", "xp.frexp([3.], xp.zeros(1, 'i8'))",
    "xp.frexp([3.], xp.zeros(2))", "xp.frexp([3., 2], None, xp.zeros((2, 2), int))", "xp.frexp([3.], out=('x', None))",
    "xp.frexp([3.], xp.zeros(1), out=(None, None))", "xp.frexp([1j])", "xp.modf([1.5, -2.5], xp.zeros(2), xp.zeros(2, 'f4'))",
    "xp.ldexp([1.], 2, xp.zeros(1, 'f4'))", "xp.ldexp([1.], 2, out=xp.zeros(1, int))", "xp.ldexp([1.], 2, out=(xp.zeros(1),))",
    "xp.ldexp([1.], [2.])", "xp.ldexp([1.], 2, out='x')", "xp.ldexp([1.], 2, out=xp.zeros(3))", "xp.ldexp([1., 2], 2, out=xp.zeros(1))",
    "a = xp.array([1., 3]); xp.ldexp(a, 2, out=a)", "a = xp.array([1., 3]); xp.frexp(a, a)"])
def test_float_parts(code):
    check(code)


@pytest.mark.parametrize("args", [
    "axis=0", "axis=-1", "axis=(0, 1)", "axis=()", "axis=None", "'f'", "'b', axis=1", "'x'", "''", "'ff'", "'Bf'", "axis=(0, 0)"])
def test_trim_zeros(args):
    check(f"xp.trim_zeros(a, {args})", a=lambda xp: xp.array([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 0]]))
    check(f"xp.trim_zeros(xp.zeros((2, 2)), {args})")


@pytest.mark.parametrize("args", ["[0, 1, 2, 0, 0]", "(0, 0, 3), 'f'", "[0, 1, 0], 'B'", "[0, 0]", "(0, 0), 'f'", "[]", "[0, 1], axis=()", "[5]"])
def test_trim_zeros_keeps_lists(args):
    check(f"xp.trim_zeros({args})")


def test_trim_zeros_is_a_view():
    a = nr.array([0, 1, 2, 0])
    nr.trim_zeros(a)[0] = 5
    assert a.tolist() == [0, 5, 2, 0]
    with pytest.raises(nr.exceptions.AxisError):
        nr.trim_zeros(a, axis=1)


@pytest.mark.parametrize("args", [
    "[[1, 2], [3, 4]], ndmax=1", "[[1, 2], [3, 4]], ndmax=2", "[[1, 2], [3]], ndmax=1", "xp.ones((2, 2)), ndmax=1", "5, ndmax=-1", "5, ndmax=65",
    "[1], ndmin=2, ndmax=1", "[xp.ones(2)], ndmax=1, dtype=float", "5, ndmax=0", "[1], ndmax=0", "((1,),), ndmax=2, ndmin=2"])
def test_ndmax(args):
    check(f"xp.array({args})")
