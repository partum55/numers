"""sin, cos and tan, computed with vector code since 1.1.0 instead of the C library, are within 1 ULP of
NumPy's (both are within 1 ULP of the exact values) at every magnitude, give NumPy's special values, and
raise NumPy's warnings. Blocks with huge inputs take the slower full reduction; the rest the fast one."""

import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(29)
FUNCS = ["sin", "cos", "tan"]
SPECIAL = [0.0, -0.0, 5e-324, -5e-324, 1e-310, 1e-300, 1e-20, 3e-8, 0.5, 0.6744, 0.7853981633974483,
           1.5707963267948966, -1.5707963267948966, 3.141592653589793, 1e6, 1647099.0, 1647099.5, 1048576.0,
           1e7, 1e22, 1e300, 1.7976931348623157e308, -1.7976931348623157e308, np.inf, -np.inf, np.nan]


def ulps(ours, theirs, dtype):
    ours, theirs = np.asarray(ours, dtype), np.asarray(theirs, dtype)
    same = (ours == theirs) | (np.isnan(ours) & np.isnan(theirs))
    spacing = np.abs(np.spacing(theirs)).astype(np.float64)
    return np.where(same, 0, np.abs(ours.astype(np.float64) - theirs.astype(np.float64)) / spacing)


def values(n, dtype):
    top = 1023 if dtype == "float64" else 127
    x = np.concatenate([R.uniform(-10, 10, n), np.ldexp(R.uniform(1, 2, n), R.integers(-30, top, n))
                        * R.choice([-1, 1], n), SPECIAL])
    with np.errstate(over="ignore"):
        return x.astype(dtype)


@pytest.mark.parametrize("name", FUNCS)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_close_to_numpy(name, dtype):
    x = values(30_000, dtype)
    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        ours = np.asarray(getattr(nr, name)(nr.asarray(x)))
        theirs = getattr(np, name)(x.astype(np.float64)).astype(dtype)
    assert ours.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(theirs))
    # float32: ours round the float64 result, like the reference here; NumPy's float32 versions can
    # be further off.
    assert ulps(ours, theirs, dtype).max() <= 1
    if name != "cos":
        for z in (0.0, -0.0):
            got = np.asarray(getattr(nr, name)(nr.asarray(np.array([z], dtype))))[0]
            assert got == 0 and np.signbit(got) == np.signbit(z)


@pytest.mark.parametrize("name", FUNCS)
def test_fast_and_full_blocks_agree(name):
    # The same values alone (fast reduction) and in blocks with one huge input (full reduction).
    x = R.uniform(-1e6, 1e6, 4096)
    alone = np.asarray(getattr(nr, name)(nr.asarray(x)))
    mixed = x.copy()
    mixed[::300] = 1e300
    got = np.asarray(getattr(nr, name)(nr.asarray(mixed)))
    keep = np.ones(x.size, bool)
    keep[::300] = False
    np.testing.assert_array_equal(got[keep], alone[keep])
    np.testing.assert_array_equal(got[~keep], getattr(np, name)(np.full((~keep).sum(), 1e300)))


@pytest.mark.parametrize("name", FUNCS)
def test_warnings_match_numpy(name):
    for v in SPECIAL:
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


@pytest.mark.parametrize("name", FUNCS)
def test_strided_out_where_and_in_place(name):
    x = R.uniform(-1e7, 1e7, 30_001)
    x[::1000] = 1e250
    a = nr.asarray(x)
    want = getattr(np, name)(x[::3])
    np.testing.assert_allclose(np.asarray(getattr(nr, name)(a[::3])), want, rtol=3e-16, atol=1e-300)
    b = a[::3].copy()
    getattr(nr, name)(b, out=b)
    np.testing.assert_allclose(np.asarray(b), want, rtol=3e-16, atol=1e-300)
    mask = R.random(x.size) < 0.5
    out = nr.zeros(x.size)
    getattr(nr, name)(a, out=out, where=nr.asarray(mask))
    np.testing.assert_allclose(np.asarray(out), np.where(mask, getattr(np, name)(x), 0.0), rtol=3e-16, atol=1e-300)
    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        np.testing.assert_allclose(np.asarray(getattr(nr, name)(a)), getattr(np, name)(x), rtol=3e-16, atol=1e-300)
