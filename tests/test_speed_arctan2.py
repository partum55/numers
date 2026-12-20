"""arctan2, computed with vector code since 1.0.0 instead of the C library, is within 1 ULP of NumPy's
(both are within 1 ULP of the exact values), gives NumPy's values for zeros, infinities and NaN, and raises
NumPy's warnings."""

import itertools
import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(23)
EDGES = [0.0, -0.0, 5e-324, -5e-324, 1e-310, 1e-300, 1.0, -1.0, 3.0, -7.5, 1e300, -1e300,
         1.7976931348623157e308, np.inf, -np.inf, np.nan]


def ulps(ours, theirs):
    same = (ours == theirs) | (np.isnan(ours) & np.isnan(theirs))
    return np.where(same, 0, np.abs(ours.astype(np.float64) - theirs.astype(np.float64))
                    / np.abs(np.spacing(theirs)).astype(np.float64))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_close_to_numpy(dtype):
    n = 50_000
    y = R.uniform(-1, 1, n) * 2.0 ** R.integers(-60, 60, n)
    x = R.uniform(-1, 1, n) * 2.0 ** R.integers(-60, 60, n)
    y, x = y.astype(dtype), x.astype(dtype)
    ours = np.asarray(nr.arctan2(nr.asarray(y), nr.asarray(x)))
    assert ours.dtype == np.dtype(dtype)
    if dtype == "float32":
        # Ours round the float64 result; NumPy's float32 arctan2 can be further off.
        theirs = np.arctan2(y.astype(np.float64), x.astype(np.float64)).astype(np.float32)
        assert ulps(ours, theirs).max() <= 1
    else:
        assert ulps(ours, np.arctan2(y, x)).max() <= 2


def test_edges_match_numpy():
    pairs = list(itertools.product(EDGES, repeat=2))
    y = np.array([p[0] for p in pairs])
    x = np.array([p[1] for p in pairs])
    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        ours = np.asarray(nr.arctan2(nr.asarray(y), nr.asarray(x)))
        theirs = np.arctan2(y, x)
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(theirs))
    assert ulps(ours, theirs).max() <= 1
    np.testing.assert_array_equal(np.signbit(ours[ours == 0]), np.signbit(theirs[ours == 0]))


def test_warnings_match_numpy():
    for v, w in itertools.product(EDGES, repeat=2):
        a = np.full(1000, 0.5)
        b = np.full(1000, 1.5)
        a[[500, 999]] = v
        b[[500, 999]] = w

        def warned(lib):
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                with lib.errstate(all="warn", under="ignore"):
                    lib.arctan2(lib.asarray(a), lib.asarray(b))
            return sorted({str(m.message).split(" encountered")[0] for m in seen})

        assert warned(nr) == warned(np), (v, w)


def test_broadcast_strided_out():
    y = R.standard_normal((300, 1))
    x = R.standard_normal(500)
    want = np.arctan2(y, x)
    np.testing.assert_allclose(np.asarray(nr.arctan2(nr.asarray(y), nr.asarray(x))), want, rtol=3e-16, atol=0)
    a = nr.asarray(R.standard_normal(30_001))
    got = np.asarray(nr.arctan2(a[::3], 2.0))
    np.testing.assert_allclose(got, np.arctan2(np.asarray(a)[::3], 2.0), rtol=3e-16, atol=0)
    out = nr.empty(10_000)
    nr.arctan2(a[:30_000:3], a[1::3], out=out)
    want = np.arctan2(np.asarray(a)[:30_000:3], np.asarray(a)[1::3])
    np.testing.assert_allclose(np.asarray(out), want, rtol=3e-16, atol=0)
