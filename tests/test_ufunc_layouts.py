"""A ufunc gives the same results and reports the same errors however its operands lie in memory."""

import warnings

import numers as nr
import numpy as np
import pytest

UNARY = ["sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "cbrt", "sqrt", "absolute"]
BINARY = ["add", "subtract", "multiply", "divide", "power", "arctan2", "hypot", "logaddexp", "fmod"]
SPECIAL = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 1e-30, -1e-30, 88.0, -104.0, 1e30, np.inf, -np.inf, np.nan]


def run(call):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = np.asarray(call())
    return out, sorted({str(w.message) for w in seen})


def data(dtype, seed):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(size=700) * 3, rng.permutation(SPECIAL * 3)]).astype(dtype)
    return x + 1j * x[::-1] if dtype.startswith("c") else x


def layouts(ufunc, *xs):
    def spread(x, step):
        wide = nr.zeros(len(x) * abs(step), dtype=x.dtype)
        wide[::step] = nr.array(x)
        return wide[::step]

    flat = [nr.array(x) for x in xs]
    want = run(lambda: ufunc(*flat))
    out = nr.zeros(3 * len(xs[0]), dtype=want[0].dtype)
    yield want
    yield run(lambda: ufunc(*[spread(x, 2) for x in xs]))
    yield run(lambda: ufunc(*[spread(x, -3) for x in xs]))
    yield run(lambda: ufunc(*flat, out=out[::3]))
    if want[0].dtype == xs[0].dtype:
        yield run(lambda: ufunc(*flat, out=flat[0]))


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("name", UNARY + BINARY)
def test_same_in_every_layout(name, dtype):
    if dtype.startswith("c") and name in {"cbrt", "arctan2", "hypot", "logaddexp", "fmod"}:
        return
    xs = [data(dtype, k) for k in range(1 + (name in BINARY))]
    ufunc = getattr(nr, name)
    first, *others = layouts(ufunc, *xs)
    for got in others:
        np.testing.assert_array_equal(got[0], first[0])
        assert got[1] == first[1]


@pytest.mark.parametrize("dtype", ["complex64", "complex128", "float32", "float64", "int64"])
@pytest.mark.parametrize("deg", [False, True])
def test_angle(dtype, deg):
    x = data("float64", 0) if dtype != "int64" else np.arange(-300, 300)
    x = (x + 1j * x[::-1] if dtype.startswith("c") else x).astype(dtype)
    got, want = np.asarray(nr.angle(nr.array(x), deg)), np.angle(x, deg)
    assert got.dtype == want.dtype
    np.testing.assert_allclose(got, want, rtol=4 * np.finfo(want.dtype).eps)
    np.testing.assert_array_equal(np.signbit(got[got == 0]), np.signbit(want[want == 0]))


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_absolute_of_complex(dtype):
    real = np.float32 if dtype == "complex64" else np.float64
    rng, top = np.random.default_rng(0), np.finfo(real).maxexp
    x, y = (np.ldexp(rng.normal(size=20000), rng.integers(-top, top - 4, 20000)).astype(real) for _ in range(2))
    y[::2] = x[::2] * rng.uniform(-3, 3, 10000).astype(real)
    ends = np.array([0.0, -0.0, 1.0, np.inf, -np.inf, np.nan, np.finfo(real).tiny, np.finfo(real).max / 2], real)
    x, y = np.append(x, np.repeat(ends, 8)), np.append(y, np.tile(ends, 8))
    z = np.empty(len(x), dtype)
    z.real, z.imag = x, y
    got, want = np.asarray(abs(nr.array(z))), np.hypot(x.astype(np.longdouble), y).astype(real)
    np.testing.assert_array_equal(np.isfinite(got), np.isfinite(want))
    np.testing.assert_array_max_ulp(got[np.isfinite(want)], want[np.isfinite(want)], 1)
    np.testing.assert_array_equal(got[~np.isfinite(want)], want[~np.isfinite(want)])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("exponent", [-1.0, 0.5, 1.0, 2.0, 3.0, 1.7])
def test_power_of_one_exponent(dtype, exponent):
    x = np.abs(data(dtype, 0))
    a, e = nr.array(x), nr.array(exponent, dtype=dtype)
    want = np.asarray(nr.power(a, e))
    np.testing.assert_array_equal(np.asarray(nr.power(a[::-1], e))[::-1], want)
    # One number goes through the C library.
    ends = np.isfinite(want)
    one = np.array([nr.power(v, e) for v in a], dtype)
    np.testing.assert_array_equal(one[~ends], want[~ends])
    np.testing.assert_array_max_ulp(one[ends], want[ends], 1)
    if exponent in {-1.0, 0.5, 1.0, 2.0}:
        # NumPy squares, divides and takes roots; without AVX-512 the C library's function is used here.
        with np.errstate(all="ignore"):
            numpy = x**exponent
        np.testing.assert_array_equal(want[~ends], numpy[~ends])
        np.testing.assert_array_max_ulp(want[ends], numpy[ends], 1)
