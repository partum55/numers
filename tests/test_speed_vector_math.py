"""exp2, log2, log10, expm1, log1p, sinh, cosh, arcsinh, arccosh and arctanh, computed with vector code
since 1.0.0 instead of the C library, are within 1 ULP of NumPy's (both are within 1 ULP of the exact
values), give NumPy's special values, and raise NumPy's warnings."""

import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(17)
FUNCS = {
    "exp2": (-1100, 1100), "log2": (0, 1e300), "log10": (0, 1e300), "expm1": (-50, 720),
    "log1p": (-1, 1e10), "sinh": (-720, 720), "cosh": (-720, 720), "arcsinh": (-1e300, 1e300),
    "arccosh": (1, 1e300), "arctanh": (-1, 1),
}
SPECIAL = [0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 1e-310, -1e-310, 5e-324, 1e-20, -1e-20, 3e-8, 0.3465, 1.9, 22.0,
           36.5, -36.5, 40.5, -40.5, 709.0, 709.8, 710.4, 710.6, -710.6, 1023.0, 1024.0, -1022.5, -1080.0,
           2.0**28, 2.0**28 + 1, 1e300, 1.7976931348623157e308, -1.7976931348623157e308,
           np.inf, -np.inf, np.nan]


def values(lo, hi, n, dtype):
    x = np.concatenate([R.uniform(max(lo, -50), min(hi, 50), n), R.uniform(-1, 1, n),
                        np.exp(R.uniform(-700, 700, n)) * R.choice([-1, 1], n), SPECIAL])
    with np.errstate(over="ignore"):
        return x.astype(dtype)


def ulps(ours, theirs, dtype):
    ours, theirs = np.asarray(ours, dtype), np.asarray(theirs, dtype)
    same = (ours == theirs) | (np.isnan(ours) & np.isnan(theirs))
    spacing = np.abs(np.spacing(theirs)).astype(np.float64)
    return np.where(same, 0, np.abs(ours.astype(np.float64) - theirs.astype(np.float64)) / spacing)


@pytest.mark.parametrize("name", FUNCS)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_close_to_numpy(name, dtype):
    x = values(*FUNCS[name], 20_000, dtype)
    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        ours = np.asarray(getattr(nr, name)(nr.asarray(x)))
        theirs = getattr(np, name)(x)
    assert ours.dtype == theirs.dtype
    finite = np.isfinite(theirs)
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(theirs))
    np.testing.assert_array_equal(ours[~finite & ~np.isnan(theirs)], theirs[~finite & ~np.isnan(theirs)])
    # Within 1 ULP of the exact value each, so at most 2 apart.
    worst = ulps(ours[finite], theirs[finite], dtype).max(initial=0)
    assert worst <= 2, worst
    # Signs of zero and odd symmetry.
    if name in ("expm1", "log1p", "sinh", "arcsinh", "arctanh"):
        for z in (0.0, -0.0):
            assert np.signbit(np.asarray(getattr(nr, name)(nr.asarray(np.array([z], dtype))))[0]) == np.signbit(z)


@pytest.mark.parametrize("name", FUNCS)
def test_warnings_match_numpy(name):
    for v in SPECIAL + [-2.0, -0.5, 1.5, -1.5]:
        x = np.full(1000, 0.5 if name != "arccosh" else 1.5)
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
    k = np.arange(-1074, 1024, dtype=np.float64)
    p = np.ldexp(1.0, k.astype(int))
    np.testing.assert_array_equal(np.asarray(nr.log2(nr.asarray(p))), k)
    np.testing.assert_array_equal(np.asarray(nr.exp2(nr.asarray(k))), p)
    tens = 10.0 ** np.arange(23)
    np.testing.assert_array_equal(np.asarray(nr.log10(nr.asarray(tens))), np.arange(23.0))
    assert np.asarray(nr.cosh(nr.asarray([0.0])))[0] == 1.0
    assert np.asarray(nr.arccosh(nr.asarray([1.0])))[0] == 0.0


@pytest.mark.parametrize("name", FUNCS)
def test_strided_out_and_in_place(name):
    lo, hi = FUNCS[name]
    x = R.uniform(max(lo, -5), min(hi, 5), 300_001)
    a = nr.asarray(x)
    want = getattr(np, name)(x[::3])
    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        np.testing.assert_allclose(np.asarray(getattr(nr, name)(a[::3])), want, rtol=5e-16, atol=0)
        b = a[::3].copy()
        getattr(nr, name)(b, out=b)
    np.testing.assert_allclose(np.asarray(b), want, rtol=5e-16, atol=0)
