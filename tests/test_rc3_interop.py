"""NumPy functions and ufuncs on numers arrays (an explicit interop test: needs NumPy)."""

import decimal
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")

import numers as nr  # noqa: E402

a = nr.arange(6.0).reshape(2, 3)
n = np.arange(6.0).reshape(2, 3)


def same(got, want, kind=nr.Array):
    assert type(got) is kind
    assert np.asarray(got).dtype == want.dtype and np.asarray(got).tolist() == want.tolist()


def test_operators_return_numers():
    same(n + a, n + n)
    same(a + n, n + n)
    same(n @ a.T, n @ n.T)
    same(np.float64(2) * a, 2.0 * n)
    same(n > a, n > n)
    same(np.ones(3) + nr.float32(2), np.full(3, 3.0))


def test_ufunc_methods():
    same(np.sin(a), np.sin(n))
    same(np.add.reduce(a), np.add.reduce(n))
    same(np.add.accumulate(a, axis=1), np.add.accumulate(n, axis=1))
    same(np.multiply.outer(a, n), np.multiply.outer(n, n))
    b = nr.zeros(3)
    np.add.at(b, [0, 0, 2], 1)
    assert b.tolist() == [2, 0, 1]
    o = nr.zeros((2, 3))
    assert np.add(a, 1, out=o) is o and o.tolist() == (n + 1).tolist()


def test_numpy_out_is_written():
    o = np.zeros((2, 3))
    assert np.add(a, 1, out=o) is o and o.tolist() == (n + 1).tolist()
    assert np.add(n, a, where=a > 2, out=o) is o and o[1].tolist() == [6, 8, 10]
    c = np.ones((2, 3))
    c += a
    assert type(c) is np.ndarray and c.tolist() == (n + 1).tolist()
    np.copyto(c, a)
    assert c.tolist() == n.tolist()
    s = np.zeros(3)
    assert np.sum(a, axis=0, out=s) is s and s.tolist() == [3, 5, 7]
    t = np.zeros(3)
    np.add.at(t, nr.array([0, 0]), nr.array([1.0, 2.0]))
    assert t.tolist() == [3, 0, 0]


def test_numpy_takes_over_what_numers_lacks():
    assert np.concatenate([nr.arange(2), np.array(["x"])]).tolist() == ["0", "1", "x"]
    r = np.add(nr.arange(3), decimal.Decimal(1))
    assert r.dtype == object and r.tolist() == [1, 2, 3]
    big = np.arange(3, dtype=">i4")
    assert np.add(nr.arange(3), big).tolist() == [0, 2, 4]
    assert np.add(a, 1, order="F").flags.f_contiguous
    f = np.frompyfunc(lambda x: x + 1, 1, 1)
    assert f(nr.arange(3)).tolist() == [1, 2, 3]
    days = np.array(["2020-01-01"], "M8[D]") + nr.array([1])
    assert days.tolist()[0].day == 2
    o = nr.zeros((2, 3))
    assert np.add(a, 1, out=o, order="C", subok=False) is o and o[0, 0] == 1
    assert np.result_type(a, np.float32) == np.dtype("f8") and isinstance(np.result_type(a), np.dtype)


def test_subclasses_and_other_overrides():
    m = np.matrix([[1.0, 2.0, 3.0]])
    assert type(m + a) is np.matrix and type(np.concatenate([m, a])) is np.matrix
    masked = np.ma.array([1.0, 2.0, 3.0], mask=[0, 1, 0])
    assert (masked + nr.ones(3)).tolist() == [2, None, 4]

    class Other:
        def __array_ufunc__(self, *args, **kwargs):
            return "other"

        def __array_function__(self, *args, **kwargs):
            return "other"

    assert np.add(a, Other()) == "other" and np.concatenate([a, Other()]) == "other"


def test_functions():
    same(np.concatenate([a, n]), np.concatenate([n, n]))
    same(np.where(a > 1, a, n), n)
    same(np.mean(a, axis=0), np.mean(n, axis=0))
    same(np.linalg.norm(a, axis=1), np.linalg.norm(n, axis=1))
    parts = np.split(a, 2)
    assert type(parts) is list and [type(p) for p in parts] == [nr.Array] * 2
    i, j = np.nonzero(a)
    assert i.tolist() == [0, 0, 1, 1, 1] and j.tolist() == [1, 2, 0, 1, 2]
    assert np.shape(a) == (2, 3) and np.ndim(a) == 2 and np.size(a) == 6
    same(np.lib.stride_tricks.sliding_window_view(nr.arange(4), 2), np.array([[0, 1], [1, 2], [2, 3]]), np.ndarray)
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(nr.zeros((2, 2)))
    with pytest.raises(ValueError, match="same number of dimensions"):
        np.concatenate([a, nr.zeros((2, 2, 2))])


def test_numpy_testing_and_zero_copy():
    np.testing.assert_array_equal(a, n)
    np.testing.assert_allclose(a, nr.array(n))
    np.testing.assert_equal(a, n)
    np.testing.assert_almost_equal(a, n)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(a, n + 1)
    b = nr.zeros(3)
    view = np.asarray(b)
    view[1] = 5
    assert b[1] == 5 and np.shares_memory(view, b)
    assert np.asarray(nr.float32(2)).dtype == np.float32 and np.array(nr.int8(3), dtype="f8") == 3


@pytest.mark.filterwarnings("error")
def test_numpy_error_handling_applies():
    zero, seen = nr.array([1.0, 0.0]), []
    before = nr.geterr()
    with np.errstate(divide="ignore"):
        assert np.divide(1, zero).tolist() == [1, np.inf]
        assert type(np.ones(2) / zero) is nr.Array
    with np.errstate(divide="raise"), pytest.raises(FloatingPointError):
        np.divide(1, zero)
    with np.errstate(divide="call", call=lambda kind, flag: seen.append(kind)):
        np.divide(1, zero)
    assert seen == ["divide by zero"] and nr.geterr() == before
    with pytest.raises(RuntimeWarning, match="divide by zero encountered in divide"):
        np.divide(1, zero)


def test_numers_does_not_import_numpy():
    code = "import sys, numers; numers.ones(3) + 1; assert 'numpy' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
