"""``a[m]`` and ``a[m] = v`` copy stretches of a bool mask that are all false or all true at once, and
place few true elements one by one, since 1.1.0; the results are NumPy's for every mask pattern, dtype
and size."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(7)
SIZES = [0, 1, 63, 64, 65, 4095, 4096, 4097, 20000, 70000, 140001]


def masks(n):
    i = np.arange(n)
    yield "sorted", i > n // 3
    yield "range", (i > n // 5) & (i < 3 * n // 4)
    yield "random", R.random(n) < 0.5
    yield "sparse", R.random(n) < 0.02
    yield "dense", R.random(n) < 0.98
    yield "none", np.zeros(n, bool)
    yield "all", np.ones(n, bool)
    yield "stripes", (i // 64) % 2 == 0
    yield "edges", (i % 4096 == 0) | (i % 4096 == 4095)


@pytest.mark.parametrize("n", SIZES)
def test_select_and_place(n):
    x = np.arange(n, dtype="f8") * 1.5 - 7
    for name, m in masks(n):
        a, am = nr.asarray(x), nr.asarray(m)
        np.testing.assert_array_equal(np.asarray(a[am]), x[m], err_msg=name)
        v = -np.arange(int(m.sum()), dtype="f8") - 1
        want = x.copy()
        want[m] = v
        a[am] = nr.asarray(v)
        np.testing.assert_array_equal(np.asarray(a), want, err_msg=name)
        a[am] = 2.5
        want[m] = 2.5
        np.testing.assert_array_equal(np.asarray(a), want, err_msg=name)


@pytest.mark.parametrize("dtype", ["?", "i1", "u2", "f2", "i4", "f4", "i8", "c8", "c16"])
def test_dtypes(dtype):
    n = 70000
    x = (np.arange(n) % 113).astype(dtype)
    for name, m in masks(n):
        a = nr.asarray(x)
        np.testing.assert_array_equal(np.asarray(a[nr.asarray(m)]), x[m], err_msg=name)
        v = x[m][::-1].copy()
        want = x.copy()
        want[m] = v
        a[nr.asarray(m)] = nr.asarray(v)
        np.testing.assert_array_equal(np.asarray(a), want, err_msg=name)


def test_true_bytes_other_than_one():
    n = 20000
    raw = np.zeros(n, np.uint8)
    raw[5000:15000] = 2
    raw[17000::3] = 255
    m = raw.view(bool)
    x = np.arange(n, dtype="f8")
    a = nr.asarray(x)
    am = nr.asarray(raw).view(nr.bool)
    np.testing.assert_array_equal(np.asarray(a[am]), x[m])
    v = -np.arange(int(m.sum()), dtype="f8")
    want = x.copy()
    want[m] = v
    a[am] = nr.asarray(v)
    np.testing.assert_array_equal(np.asarray(a), want)


def test_blocks_and_views():
    x = np.arange(70000 * 3, dtype="f8").reshape(70000, 3)
    for name, m in masks(70000):
        a = nr.asarray(x)
        np.testing.assert_array_equal(np.asarray(a[nr.asarray(m)]), x[m], err_msg=name)
    y = np.arange(140000, dtype="i4")[::2]
    m = y > 30000
    np.testing.assert_array_equal(np.asarray(nr.asarray(y)[nr.asarray(m)]), y[m])


def test_errors_unchanged():
    a = nr.arange(10.0)
    with pytest.raises(ValueError):
        a[nr.arange(10) > 4] = nr.arange(3.0)
    with pytest.raises(IndexError):
        a[nr.ones(9, bool)]
