"""``reduceat`` of ``add``, ``maximum``, ``minimum``, ``fmax`` and ``fmin`` on real numbers runs a loop for
the one function, without a check of floating point errors per element, since 1.0.0; results that are not
finite, and zeros from ``maximum`` and ``minimum``, are computed again by the checked loop, so the
results and warnings are as before. They are NumPy's."""

import functools
import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(13)
OPS = ["add", "maximum", "minimum", "fmax", "fmin", "multiply", "subtract"]
DTYPES = ["i1", "u1", "i2", "u4", "i8", "u8", "f2", "f4", "f8", "c16", "?"]


def sample(shape, dtype):
    x = R.integers(-50, 50, shape)
    if dtype == "?":
        return x > 0
    if dtype[0] == "u":
        return np.abs(x).astype(dtype)
    if dtype[0] in "fc":
        return (x / 7).astype(dtype)
    return x.astype(dtype)


def same(ours, want):
    ours = np.asarray(ours)
    assert ours.dtype == want.dtype and ours.shape == want.shape
    np.testing.assert_array_equal(ours, want)
    if want.dtype.kind == "f":
        np.testing.assert_array_equal(np.signbit(ours), np.signbit(want))


INDICES = [[0], [0, 3, 7], [5, 2, 9, 9, 0], [0, 1, 2, 3], list(range(0, 300, 17)), [299], [0, 150, 299, 10]]


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_one_axis(op, dtype):
    if (dtype, op) in {("f2", "multiply"), ("f2", "subtract"), ("c16", "add")}:
        pytest.skip("float16 and complex take the checked loop, rounding as before (not as NumPy)")
    x = sample(300, dtype)
    for idx in INDICES:
        try:
            want = getattr(np, op).reduceat(x, idx)
        except TypeError:
            with pytest.raises(TypeError):
                getattr(nr, op).reduceat(nr.asarray(x), nr.asarray(idx))
            return
        same(getattr(nr, op).reduceat(nr.asarray(x), nr.asarray(idx)), want)


@pytest.mark.parametrize("op", ["add", "maximum", "fmin"])
@pytest.mark.parametrize("dtype", ["i4", "f4", "f8"])
def test_axes_and_layouts(op, dtype):
    x = sample((40, 30), dtype)
    for w in (x, x.T, x[::2, ::-3]):
        for axis in (0, 1, -1):
            n = w.shape[axis]
            idx = [0, n // 3, n // 2, n - 1, 1]
            same(getattr(nr, op).reduceat(nr.asarray(w), nr.asarray(idx), axis=axis),
                 getattr(np, op).reduceat(w, idx, axis=axis))
    x3 = sample((4, 5, 6), dtype)
    same(getattr(nr, op).reduceat(nr.asarray(x3), nr.asarray([0, 2, 4]), axis=1),
         getattr(np, op).reduceat(x3, [0, 2, 4], axis=1))


def test_long_segments_sum_pairwise():
    x = R.random(100_001)
    for idx in ([0], [0, 50_000], list(range(0, 100_001, 997))):
        same(nr.add.reduceat(nr.asarray(x), nr.asarray(idx)), np.add.reduceat(x, idx))
    f = R.random(70_000).astype("f4")
    same(nr.add.reduceat(nr.asarray(f), nr.asarray([0, 3, 40_000])), np.add.reduceat(f, [0, 3, 40_000]))


def test_specials_and_warnings():
    x = np.array([1.0, np.nan, 2.0, np.inf, -np.inf, 3.0, 1e308, 1e308, -0.0, 0.0, -0.0, 5.0])
    idx = [0, 2, 3, 6, 8, 10, 11]
    for op in ("add", "maximum", "minimum", "fmax", "fmin"):
        with warnings.catch_warnings(record=True) as ours_w:
            warnings.simplefilter("always")
            with nr.errstate(all="warn"):
                ours = getattr(nr, op).reduceat(nr.asarray(x), nr.asarray(idx))
        with warnings.catch_warnings(record=True) as want_w:
            warnings.simplefilter("always")
            with np.errstate(all="warn"):
                want = getattr(np, op).reduceat(x, idx)
        np.testing.assert_array_equal(np.asarray(ours), want)
        assert sorted(str(w.message) for w in ours_w) == sorted(str(w.message) for w in want_w), op
    # Zeros keep the sign that folding in order gives, as before.
    z = np.array([-0.0, 0.0, 0.0, -0.0, 1.0, -0.0])
    for op in ("maximum", "minimum", "fmax", "fmin", "add"):
        f = getattr(nr, op)
        ours = np.asarray(f.reduceat(nr.asarray(z), nr.asarray([0, 2, 4])))
        want = np.array([float(functools.reduce(f, [nr.float64(v) for v in z[a:b]]))
                         for a, b in ((0, 2), (2, 4), (4, 6))])
        np.testing.assert_array_equal(ours, want)
        np.testing.assert_array_equal(np.signbit(ours), np.signbit(want), err_msg=op)


def test_integer_wraps_and_options():
    x = np.array([120, 10, 100, -128, -1], dtype="i1")
    same(nr.add.reduceat(nr.asarray(x), nr.asarray([0, 3])), np.add.reduceat(x, [0, 3]))
    y = sample(50, "i2")
    same(nr.add.reduceat(nr.asarray(y), nr.asarray([0, 10]), dtype="f8"), np.add.reduceat(y, [0, 10], dtype="f8"))
    out = nr.zeros(2, "i2")
    r = nr.maximum.reduceat(nr.asarray(y), nr.asarray([0, 10]), out=out)
    assert r is out
    same(out, np.maximum.reduceat(y, [0, 10]))
    with pytest.raises(IndexError):
        nr.add.reduceat(nr.asarray(y), nr.asarray([0, 50]))
