"""sum over leading axes of a contiguous array adds rows in turn, as NumPy does, and vecdot of floats uses
the dot kernel's vector lanes, since 1.0.0; results match NumPy's."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(37)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u1", "?", "c16", "f2"])
def test_sum_leading_axis_matches_numpy(dtype):
    for shape, axis in [((50, 37), 0), ((7, 9, 11), 0), ((1, 5), 0), ((40, 1), 0), ((6, 7, 8), (0, 1)),
                        ((300, 300), 0), ((300, 300), 1)]:
        x = (R.standard_normal(shape) * 100).astype(dtype) if dtype != "?" else R.random(shape) < 0.5
        if dtype == "c16":
            x = x + 1j * x[::-1]
        for v in [x, np.asfortranarray(x), x[::-1]]:
            ours = np.asarray(nr.sum(nr.asarray(v), axis=axis))
            want = np.sum(v, axis=axis)
            assert ours.dtype == want.dtype
            if dtype in ("f8", "f4") and v.flags.c_contiguous and axis == 0 and want.size > 1:
                # Rows added in turn, as NumPy does: the same bits.
                np.testing.assert_array_equal(ours, want)
            else:
                scale = np.sum(np.abs(v), axis=axis) if dtype != "?" else 0
                tol = {"f4": 1e-6, "f2": 1e-3}.get(dtype, 1e-14)
                np.testing.assert_allclose(ours, want, rtol=0, atol=np.max(tol * scale, initial=0))


def test_sum_leading_axis_options():
    x = R.standard_normal((40, 30))
    a = nr.asarray(x)
    np.testing.assert_array_equal(np.asarray(nr.sum(a, axis=0, keepdims=True)), np.sum(x, axis=0, keepdims=True))
    np.testing.assert_array_equal(np.asarray(nr.sum(a, axis=0, initial=5.0)), np.sum(x, axis=0, initial=5.0))
    where = R.random((40, 30)) < 0.5
    np.testing.assert_allclose(np.asarray(nr.sum(a, axis=0, where=nr.asarray(where))), np.sum(x, axis=0, where=where))
    out = nr.zeros(30)
    nr.sum(a, axis=0, out=out)
    np.testing.assert_array_equal(np.asarray(out), np.sum(x, axis=0))
    y = x.copy()
    y[3, 4] = np.nan
    y[5, 6] = np.inf
    np.testing.assert_array_equal(np.asarray(nr.sum(nr.asarray(y), axis=0)), np.sum(y, axis=0))
    big = np.full((3, 4), 1e308)
    with np.errstate(over="ignore"):
        np.testing.assert_array_equal(np.asarray(nr.sum(nr.asarray(big), axis=0)), np.sum(big, axis=0))
    assert np.asarray(nr.sum(nr.asarray(np.zeros((0, 3))), axis=0)).tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "c16"])
def test_vecdot_matches_numpy(dtype):
    for shape in [(5,), (31,), (32,), (33,), (1000,), (100_003,), (7, 10), (300, 64), (4, 3, 1000)]:
        a = R.standard_normal(shape).astype(dtype)
        b = R.standard_normal(shape[-1:]).astype(dtype)
        if dtype == "c16":
            a = a + 1j * a
            b = b - 2j * b
        for x, y in [(a, b), (a[..., ::-1], b), (a, a)]:
            ours = np.asarray(nr.vecdot(nr.asarray(x), nr.asarray(y)))
            want = np.vecdot(x, y)
            assert ours.dtype == want.dtype and ours.shape == want.shape
            tol = {"f8": 1e-12, "f4": 1e-4, "c16": 1e-12, "i8": 0}[dtype]
            np.testing.assert_allclose(ours, want, rtol=tol, atol=tol * np.abs(want).max() if tol else 0)
    a = R.standard_normal((6, 50))
    np.testing.assert_allclose(np.asarray(nr.vecdot(nr.asarray(a), nr.asarray(a), axis=0)), np.vecdot(a, a, axis=0))
