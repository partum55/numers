"""What NumPy 2.6 added or changed."""

import numers as nr
import numpy as np
import pytest


@pytest.mark.parametrize("dtype", ["?", "i1", "u2", "i8", "u8", "f2", "f4", "f8", "c8", "c16", "M8[s]", "U3", "S3", "T", ">f8"])
@pytest.mark.parametrize("n", [1, 7, 16, 17, 300])
def test_partition_descending(dtype, n):
    rng = np.random.default_rng(n)
    x = rng.integers(0, 90, (2, n)).astype("U3" if dtype == "T" else dtype)
    if x.dtype.kind in "fc":
        x[0, ::5] = np.nan
    a = nr.array(x.tolist(), dtype="T") if dtype == "T" else nr.array(x)
    whole = nr.sort(a, axis=1, descending=True)
    for k in {0, n // 2, n - 1}:
        p, at = nr.partition(a, k, descending=True), nr.argpartition(a, k, descending=True)
        for q in (p, nr.take_along_axis(a, at, 1)):
            # What is before `k`, `k` and what is after are those of the sort, each in some order.
            for part in (slice(k), slice(k, k + 1), slice(k + 1, None)):
                assert repr(nr.sort(q[:, part], axis=1, descending=True)) == repr(whole[:, part])


def test_partition_arguments():
    a = nr.array([3, 1, 2])
    with pytest.raises(ValueError, match="can't be provided at the same time"):
        a.partition(1, kind="introselect", descending=True)
    assert nr.partition(a, 0, descending=None).tolist()[0] == 1


@pytest.mark.parametrize("mode", ["largest", "smallest"])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("k", [0, 1, 3])
def test_top_k(mode, axis, k):
    x = np.random.default_rng(1).permutation(20).reshape(4, 5)
    for ours, theirs in zip(nr.top_k(nr.array(x), k, axis=axis, mode=mode), np.top_k(x, k, axis=axis, mode=mode), strict=True):
        assert ours.dtype == theirs.dtype and ours.tolist() == theirs.tolist()


def test_top_k_errors():
    assert not nr.isnan(nr.top_k([nr.nan, 1, 2, nr.nan], 2)[0]).any()
    for args, kw, text in [(([1], -1), {}, "non-negative"), (([1], 1), {"mode": "x"}, "largest"), (([1], 2), {}, "out of bounds")]:
        with pytest.raises(ValueError, match=text):
            nr.top_k(*args, **kw)


@pytest.mark.parametrize("kw", [{}, {"axis": 0}, {"axis": (0, 1), "keepdims": True}, {"axis": 1, "initial": 4},
                                {"axis": 1, "initial": (9, -1), "where": [True, False, True]}])
def test_minmax(kw):
    x = np.array([[1.0, 5, 3], [7, 2, 6]])
    for ours, theirs in zip(nr.minmax(nr.array(x), **kw), np.minmax(x, **kw), strict=True):
        assert np.array_equal(np.asarray(ours), theirs)


def test_minmax_out():
    a = nr.array([[1, 5], [7, 2]])
    low, high = a[0], nr.empty(2, int)
    result = nr.minmax(a, axis=0, out=(low, high))  # `low` is memory of `a`
    assert result[0] is low and result[1] is high
    assert low.tolist() == [1, 2] and high.tolist() == [7, 5]
    for out in (low, "x", (low,)):
        with pytest.raises(TypeError):
            nr.minmax(a, axis=0, out=out)
