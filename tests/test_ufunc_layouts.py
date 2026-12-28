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


@pytest.mark.parametrize("real", ["?", "i1", "u2", "i8", "u8", "f2", "f4", "f8", "c8"])
@pytest.mark.parametrize("wide", ["c8", "c16"])
@pytest.mark.parametrize("step", [1, 3, -2])
def test_operands_cast_to_complex(real, wide, step):
    """Operands that a complex loop casts, over more than one block, of any stride, and one that is repeated."""
    rng = np.random.default_rng(5)
    a = (abs(rng.normal(size=5000)) * 30).astype(real)
    z = (rng.normal(size=5000) + 1j * rng.normal(size=5000)).astype(wide)
    if real in ("f4", "f8", "c8"):
        a[:4] = [np.nan, np.inf, -np.inf, -0.0]
    if real in ("i8", "u8"):
        a[:2] = np.iinfo(real).max, np.iinfo(real).max - 1000
    ours, theirs = (nr.asarray(a)[::step], nr.asarray(z)[::step]), (a[::step], z[::step])
    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        for f in ("add", "multiply", "equal"):
            for get in (lambda x, w: (x, w), lambda x, w: (w, x), lambda x, w: (x[7:8], w)):
                got, want = getattr(nr, f)(*get(*ours)), getattr(np, f)(*get(*theirs))
                assert got.dtype == want.dtype
                np.testing.assert_allclose(np.asarray(got), want, rtol=1e-6 if want.dtype == "c8" else 1e-14)


@pytest.mark.parametrize(("value", "kind"), [(1e300, "over"), (1e-300, "under")])
@pytest.mark.parametrize("imag", [False, True])
def test_cast_to_complex64_reports_both_parts(value, kind, imag):
    z = np.full(5000, 1 + 1j)
    z[4321] = complex(1, value) if imag else complex(value, 1)
    with pytest.raises(FloatingPointError, match=kind), nr.errstate(**{kind: "raise"}):
        nr.asarray(z).astype("c8")
    with nr.errstate(all="raise"):
        assert (nr.full(5000, 1 + 0j).astype("c8") == 1).all()


@pytest.mark.parametrize("kind", ["i1", "u1", "i2", "i4", "u4", "i8", "u8", "f4", "f8", "c16", "?"])
def test_scalar_and_array_operators_are_numpys(kind):
    """Values, dtypes, warnings and errors, of a numers scalar next to an array of every dtype."""
    import operator as o
    import warnings

    def run(f, *args):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            try:
                r = f(*args)
            except (TypeError, ValueError, OverflowError) as e:
                return type(e).__name__
        return np.asarray(r), type(r).__name__ == "generic", sorted({str(w.message) for w in seen})

    ops = [o.add, o.sub, o.mul, o.truediv, o.floordiv, o.mod, o.pow, o.lt, o.eq, o.ne, o.and_]
    for other in ["i1", "u8", "i8", "f4", "f8", "c8", "?"]:
        for value in (0, 1, 100):
            for shape in ((3,), (1,), (0,), (2, 3), ()):
                v = np.resize(np.array([0, 1, 9]), shape).astype(other)
                pairs = [(np.dtype(kind).type(value), v), (nr.dtype(kind).type(value), nr.asarray(v))]
                for op in ops:
                    for swap in (False, True):
                        want, got = (run(op, *(p[::-1] if swap else p)) for p in pairs)
                        note = f"{op.__name__} {kind} {other} {value} {shape} {swap}"
                        if isinstance(want, str) or isinstance(got, str):
                            assert isinstance(want, str) == isinstance(got, str), (note, want, got)
                            continue
                        assert got[0].dtype == want[0].dtype and got[0].shape == want[0].shape, note
                        np.testing.assert_allclose(got[0], want[0], rtol=1e-6, err_msg=note)
                        assert got[2] == want[2], note


@pytest.mark.parametrize("name", ["exp", "sqrt", "log", "negative", "absolute", "isnan", "sin"])
def test_ufunc_of_one_number(name):
    for value in (2, 2.5, True, 1 + 2j, np.int8(3), np.float32(2.5), np.uint64(2**63), -1.0, 1000.0):
        ours = nr.dtype(value.dtype.name).type(value) if isinstance(value, np.generic) else value
        results = []
        for xp, v in ((np, value), (nr, ours)):
            with np.errstate(all="ignore"), nr.errstate(all="ignore"):
                try:
                    results.append(getattr(xp, name)(v))
                except TypeError:
                    results.append(None)
        want, got = results
        assert (want is None) == (got is None), (name, value)
        if want is not None:
            assert np.asarray(got).dtype == np.asarray(want).dtype and isinstance(got, nr.generic), (name, value)
            np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-6)
