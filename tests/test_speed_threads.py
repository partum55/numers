"""Ufuncs that go through the C library one element at a time use threads from 32,768 elements since
1.0.0: their results are those of one thread, to the bit, and their floating point errors are reported
wherever in the array they happen."""

import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

UNARY = ["cbrt", "exp2", "expm1", "log2", "log10", "log1p", "sin", "cos", "tan", "arcsin", "arccos",
         "arctan", "sinh", "cosh", "arcsinh", "arccosh", "arctanh"]
BINARY = ["arctan2", "logaddexp", "logaddexp2", "float_power"]
SIZES = [32_767, 32_768, 65_537, 200_003]


def values(n, dtype, seed=0):
    r = np.random.default_rng(seed)
    x = (r.standard_normal(n) * 3).astype(dtype)
    x[::97] = r.random(len(x[::97])).astype(dtype)  # inside the domain of arcsin and the like
    return x


@pytest.mark.parametrize("name", UNARY)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_threaded_unary_same_as_one_thread(name, dtype):
    f = getattr(nr, name)
    for n in SIZES:
        x = nr.asarray(values(n, dtype))
        with nr.errstate(all="ignore"):
            whole = np.asarray(f(x))
            # 1,000 elements at a time never use threads
            pieces = np.concatenate([np.asarray(f(x[i:i + 1000])) for i in range(0, n, 1000)])
        np.testing.assert_array_equal(whole, pieces)


@pytest.mark.parametrize("name", BINARY)
def test_threaded_binary_same_as_one_thread(name):
    f = getattr(nr, name)
    for n in SIZES:
        x, y = nr.asarray(np.abs(values(n, "float64"))), nr.asarray(values(n, "float64", 1))
        with nr.errstate(all="ignore"):
            whole = np.asarray(f(x, y))
            pieces = np.concatenate([np.asarray(f(x[i:i + 1000], y[i:i + 1000])) for i in range(0, n, 1000)])
        np.testing.assert_array_equal(whole, pieces)


@pytest.mark.parametrize("name, bad, error", [
    ("arcsin", 2.0, "invalid"), ("log10", 0.0, "divide"), ("sinh", 1000.0, "overflow"),
    ("log1p", -1.0, "divide"), ("arctanh", 1.0, "divide"), ("exp2", 5000.0, "overflow"),
])
def test_errors_from_any_thread(name, bad, error):
    n = 200_003
    for at in (0, n // 2, n - 1):
        x = np.full(n, 0.5)
        x[at] = bad
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            getattr(nr, name)(nr.asarray(x))
        assert any(error in str(w.message) for w in seen), (at, [str(w.message) for w in seen])
        with nr.errstate(all="raise"), pytest.raises(FloatingPointError):
            getattr(nr, name)(nr.asarray(x))


@pytest.mark.parametrize("name", ["sinh", "arctan", "log2"])
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_threaded_strided_and_out(name):
    x = values(300_001, "float64")
    a = nr.asarray(x)
    np.testing.assert_allclose(np.asarray(getattr(nr, name)(a[::3])), getattr(np, name)(x[::3]), rtol=1e-15)
    out = nr.empty(100_001)
    getattr(nr, name)(a[::3], out=out)
    np.testing.assert_allclose(np.asarray(out), getattr(np, name)(x[::3]), rtol=1e-15)
    b = a.copy()
    getattr(nr, name)(b, out=b)
    np.testing.assert_allclose(np.asarray(b), getattr(np, name)(x), rtol=1e-15)
