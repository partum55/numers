"""Fewer than 32,768 elements whose keys take five radix passes or more (float64, wide 64-bit integers) sort
by comparison of the same keys since 1.0.0; the order is NumPy's, NaN and signed zeros included."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(17)
SIZES = [1501, 2000, 4095, 4096, 10_000, 32_767, 32_768, 40_000]


def floats(n, dtype):
    x = (R.standard_normal(n) * 1e3).astype(dtype)
    x[::97] = np.nan
    x[5::101] = -0.0
    x[7::103] = 0.0
    x[9::107] = np.inf
    x[11::109] = -np.inf
    x[13::113] = x[17]
    return x


def same(ours, want):
    ours = np.asarray(ours)
    assert ours.dtype == want.dtype
    np.testing.assert_array_equal(ours, want)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "u8", "u4"])
def test_sort_and_argsort(n, dtype):
    if dtype[0] == "f":
        x = floats(n, dtype)
    else:
        info = np.iinfo(dtype)
        x = R.integers(info.min, info.max, n, dtype=dtype, endpoint=True)
        x[::50] = x[3]
    a = nr.asarray(x)
    same(nr.sort(a), np.sort(x))
    for kind in ("stable", "mergesort"):
        same(nr.sort(a, kind=kind), np.sort(x, kind=kind))
        same(nr.argsort(a, kind=kind), np.argsort(x, kind=kind))
    order = np.asarray(nr.argsort(a))
    np.testing.assert_array_equal(x[order], np.sort(x))
    b = a.copy()
    b.sort()
    same(b, np.sort(x))


def test_zero_signs_and_rows():
    x = np.array([0.0, -0.0, 1.0, -0.0, 0.0] * 600)
    ours = np.asarray(nr.sort(nr.asarray(x), kind="stable"))
    want = np.sort(x, kind="stable")
    np.testing.assert_array_equal(np.signbit(ours), np.signbit(want))
    m = floats(3 * 5000, "f8").reshape(3, 5000)
    for axis in (0, 1, -1, None):
        same(nr.sort(nr.asarray(m), axis=axis), np.sort(m, axis=axis))
