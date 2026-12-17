"""numers.Array methods (expected values checked against NumPy 2.x)."""

import pytest

import numers as nr


def x():
    return nr.arange(12.0).reshape(3, 4) - 5


def i():
    return nr.array([[3, 1, 2], [9, 0, 4]])


def test_reductions():
    assert x().prod(axis=0).tolist() == [15.0, -0.0, -15.0, -24.0]
    assert x().max() == 6.0 and x().min(axis=1, keepdims=True).tolist() == [[-5.0], [-1.0], [3.0]]
    assert x().mean() == 0.5 and x().mean(axis=0).tolist() == [-1.0, 0.0, 1.0, 2.0]
    assert x().var(ddof=1) == 13.0
    assert x().std(axis=1).tolist() == pytest.approx([1.118033988749895] * 3)
    assert x().any() == True and i().all(axis=1).tolist() == [True, False]  # noqa: E712
    assert i().argmax() == 3 and i().argmin(axis=0).tolist() == [0, 1, 0]
    assert i().argmax(keepdims=True).tolist() == [[3]]
    assert i().sum(where=i() > 2) == 16 and x().max(initial=100) == 100
    assert x().mean(where=x() > 0) == 3.5
    assert i().prod(dtype="float32").dtype == nr.float32
    assert i().cumsum().tolist() == [3, 4, 6, 15, 15, 19]
    assert i().cumprod(axis=1).tolist() == [[3, 3, 6], [9, 0, 0]]
    with pytest.raises(ValueError, match="zero-size array to reduction operation maximum which has no identity"):
        nr.array([]).max()
    with pytest.raises(nr.exceptions.AxisError):
        i().max(axis=5)


def test_sort_search_clip_round():
    a = nr.array([3, 1, 2])
    a.sort()
    assert a.tolist() == [1, 2, 3]
    b = nr.array([5, 1, 4, 2])
    b.partition(1)
    assert b.tolist() == [1, 2, 4, 5]
    assert i().argsort().tolist() == [[1, 2, 0], [1, 2, 0]]
    assert i().argsort(axis=None).tolist() == [4, 1, 2, 0, 5, 3]
    assert i().argpartition(1)[:, 1].tolist() == [2, 2]
    assert nr.arange(5).searchsorted([2.5, 3], side="right").tolist() == [3, 4]
    assert x().clip(-1, 2)[0].tolist() == [-1.0, -1.0, -1.0, -1.0]
    assert x().clip(max=0)[2].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert (x() / 3).round(2)[0].tolist() == [-1.67, -1.33, -1.0, -0.67]
    with pytest.raises(ValueError):
        a.sort(kind="bogus")


def test_shape_and_views():
    a = x()
    r = a.ravel()
    assert r.base is a and r.shape == (12,)
    assert a.T.ravel(order="K").tolist() == a.ravel().tolist()
    assert a.flatten("F").tolist()[:3] == [-5.0, -1.0, 3.0]
    assert a[None].squeeze().shape == (3, 4) and a.swapaxes(0, 1).shape == (4, 3)
    assert a.diagonal().tolist() == [-5.0, 0.0, 5.0] and a.trace() == 0.0
    assert a.dot(nr.ones(4)).tolist() == [-14.0, 2.0, 18.0]
    assert nr.array([1 + 2j, 3 - 1j]).conj().tolist() == [1 - 2j, 3 + 1j]


def test_indexing_methods():
    assert i().take([0, 5]).tolist() == [3, 4] and i().take([1], axis=1).tolist() == [[1], [0]]
    assert i().repeat(2).tolist()[:4] == [3, 3, 1, 1]
    assert i().repeat([1, 2], axis=0).tolist() == [[3, 1, 2], [9, 0, 4], [9, 0, 4]]
    assert nr.array([0, 1, 0]).choose([[1, 2, 3], [10, 20, 30]]).tolist() == [1, 20, 3]
    assert i().compress([True, False], axis=0).tolist() == [[3, 1, 2]]
    rows, cols = i().nonzero()
    assert rows.tolist() == [0, 0, 0, 1, 1] and cols.tolist() == [0, 1, 2, 0, 2]
    p = nr.zeros(4, dtype="int64")
    p.put([0, 2], [7, 8])
    assert p.tolist() == [7, 0, 8, 0]
