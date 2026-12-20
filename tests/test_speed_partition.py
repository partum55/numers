"""partition and argpartition select by the radix key of the dtype since 1.0.0 (integer compares instead
of NaN-aware float compares); the results are valid partitions in NumPy's order: NaNs last, -0.0 equal
to 0.0."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(41)


def values(n, dtype):
    if dtype[0] in "iu":
        return R.integers(0 if dtype[0] == "u" else -50, 50, n).astype(dtype)
    if dtype == "?":
        return R.random(n) < 0.5
    x = R.standard_normal(n).astype(dtype)
    x[R.random(n) < 0.05] = np.nan
    x[R.random(n) < 0.05] = 0.0
    x[R.random(n) < 0.05] = -0.0
    x[R.random(n) < 0.02] = np.inf
    x[R.random(n) < 0.02] = -np.inf
    return x


def check(part, x, kths):
    # Every kth holds the kth smallest in NumPy's order, smaller ones before and larger ones after.
    want = np.sort(x)
    for k in kths:
        if np.isnan(want[k]) if want.dtype.kind == "f" else False:
            assert np.isnan(part[k]) and np.isnan(part[k:]).all()
            continue
        assert part[k] == want[k]
        before, after = part[:k], part[k + 1:]
        assert not (before > part[k]).any() and not np.isnan(before).any() if part.dtype.kind == "f" else not (before > part[k]).any()
        assert not (after < part[k]).any()


@pytest.mark.parametrize("dtype", ["f8", "f4", "f2", "i8", "i4", "i1", "u2", "?"])
def test_partition_and_argpartition(dtype):
    for n in [5, 17, 100, 3000]:
        x = values(n, dtype)
        for kths in [[0], [n - 1], [n // 2], [1, n // 3, n - 2]]:
            kths = sorted(set(k % n for k in kths))
            p = np.asarray(nr.partition(nr.asarray(x), kths))
            check(p, x, kths)
            idx = np.asarray(nr.argpartition(nr.asarray(x), kths))
            assert sorted(idx.tolist()) == list(range(n))
            check(x[idx], x, kths)


def test_axes_and_methods():
    x = values(20 * 37, "f8").reshape(20, 37)
    for axis in [0, 1, -1, None]:
        flat = x if axis is not None else x.ravel()
        ax = axis if axis is not None else 0
        idx = np.asarray(nr.argpartition(nr.asarray(x), 7, axis=axis))
        got = np.take_along_axis(flat, idx, axis=ax)
        for line in np.moveaxis(got, ax, -1).reshape(-1, got.shape[ax]):
            pass
        np.testing.assert_array_equal(np.sort(got, axis=ax), np.sort(flat, axis=ax))
        np.testing.assert_array_equal(np.take(got, 7, axis=ax), np.take(np.sort(flat, axis=ax), 7, axis=ax))
    a = nr.asarray(x.copy())
    a.partition(5, axis=0)
    np.testing.assert_array_equal(np.asarray(a)[5], np.sort(x, axis=0)[5])
