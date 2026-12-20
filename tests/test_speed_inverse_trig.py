"""cbrt, arctan, arcsin and arccos, computed with vector code since 1.0.0 instead of the C library, are
within 1 ULP of the exact values, give NumPy's special values, and raise NumPy's warnings.

The float64 results are checked against NumPy's functions in long double where that is wider than
double: NumPy's own float64 loops can be several ULP off on some CPUs (its AVX-512 cbrt), so they
make a poor reference."""

import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(19)
FUNCS = {"cbrt": 1e300, "arctan": 1e300, "arcsin": 1.0, "arccos": 1.0}
SPECIAL = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 0.4375, 0.6875, 1.1875, 2.4375, 0.975, -0.975, 1e-310, -1e-310,
           5e-324, 1e-20, -1e-20, 1e-9, 3e-8, 1.0000000000000002, -1.0000000000000002, 1.5, 8.0, -27.0, 1e20,
           2.0**66, 1e300, 1.7976931348623157e308, -1.7976931348623157e308, np.inf, -np.inf, np.nan]


def values(top, n, dtype):
    x = np.concatenate([R.uniform(-1, 1, n), R.uniform(-min(top, 50), min(top, 50), n),
                        np.exp(R.uniform(-745, np.log(top), n)) * R.choice([-1, 1], n), SPECIAL])
    with np.errstate(over="ignore"):
        return x.astype(dtype)


WIDE = np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant


def reference(name, x):
    """The function in long double rounded to `x`'s type, or NumPy's own result without long double."""
    if WIDE and x.dtype == np.float64:
        with np.errstate(all="ignore"):
            return getattr(np, name)(x.astype(np.longdouble)).astype(np.float64)
    return getattr(np, name)(x)


def ulps(ours, theirs, dtype):
    ours, theirs = np.asarray(ours, dtype), np.asarray(theirs, dtype)
    same = (ours == theirs) | (np.isnan(ours) & np.isnan(theirs))
    spacing = np.abs(np.spacing(theirs)).astype(np.float64)
    return np.where(same, 0, np.abs(ours.astype(np.float64) - theirs.astype(np.float64)) / spacing)


@pytest.mark.parametrize("name", FUNCS)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_close_to_numpy(name, dtype):
    x = values(FUNCS[name], 20_000, dtype)
    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        ours = np.asarray(getattr(nr, name)(nr.asarray(x)))
        theirs = getattr(np, name)(x)
    assert ours.dtype == theirs.dtype
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(theirs))
    finite = np.isfinite(theirs)
    np.testing.assert_array_equal(ours[np.isinf(theirs)], theirs[np.isinf(theirs)])
    if dtype == "float32":
        # NumPy's float32 versions are up to 3 ULP off; ours round the float64 result, as here.
        with np.errstate(all="ignore"):
            theirs = getattr(np, name)(x.astype(np.float64)).astype(np.float32)
        worst = ulps(ours[finite], theirs[finite], dtype).max(initial=0)
        assert worst <= 1, worst
    else:
        theirs = reference(name, x)
        worst = ulps(ours[finite], theirs[finite], dtype).max(initial=0)
        assert worst <= (1 if WIDE else 2), worst
    if name != "arccos":
        for z in (0.0, -0.0):
            got = np.asarray(getattr(nr, name)(nr.asarray(np.array([z], dtype))))[0]
            assert got == 0 and np.signbit(got) == np.signbit(z)


@pytest.mark.parametrize("name", FUNCS)
def test_warnings_match_numpy(name):
    for v in SPECIAL + [-2.0, 3.0]:
        x = np.full(1000, 0.5)
        x[500] = v
        x[999] = v

        def warned(lib):
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                with lib.errstate(all="warn", under="ignore"):
                    getattr(lib, name)(lib.asarray(x))
            return sorted({str(w.message).split(" encountered")[0] for w in seen})

        assert warned(nr) == warned(np), v


def test_exact_values():
    c = np.ldexp(1.0, np.arange(-358, 341))
    np.testing.assert_array_equal(np.asarray(nr.cbrt(nr.asarray(c**3))), c)
    np.testing.assert_array_equal(np.asarray(nr.cbrt(nr.asarray([27.0, -8.0, 1e-300]))), [3.0, -2.0, 1e-100])
    x = nr.asarray([1.0, -1.0, np.inf, -np.inf])
    np.testing.assert_array_equal(np.asarray(nr.arcsin(x[:2])), [np.pi / 2, -np.pi / 2])
    np.testing.assert_array_equal(np.asarray(nr.arccos(x[:2])), [0.0, np.pi])
    np.testing.assert_array_equal(np.asarray(nr.arctan(x)), np.arctan(np.asarray(x)))


@pytest.mark.parametrize("name", FUNCS)
def test_strided_out_and_in_place(name):
    x = R.uniform(-1, 1, 300_001)
    a = nr.asarray(x)
    want = reference(name, x[::3])
    np.testing.assert_allclose(np.asarray(getattr(nr, name)(a[::3])), want, rtol=5e-16, atol=0)
    b = a[::3].copy()
    getattr(nr, name)(b, out=b)
    np.testing.assert_allclose(np.asarray(b), want, rtol=5e-16, atol=0)
