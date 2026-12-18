"""Set routines and indexing helpers (expected values checked against NumPy 2.x)."""

import pytest

import numers as nr


def test_unique_and_sets():
    assert nr.unique([3, 1, 2, 1]).tolist() == [1, 2, 3]
    v, idx, inv, cnt = nr.unique([3, 1, 2, 1], return_index=True, return_inverse=True, return_counts=True)
    assert (idx.tolist(), inv.tolist(), cnt.tolist()) == ([1, 2, 0], [2, 0, 1, 0], [2, 1, 1])
    r = nr.unique_all([2, 1, 2])
    assert r.values.tolist() == [1, 2] and r.counts.tolist() == [1, 2] and r.indices.tolist() == [1, 0]
    assert nr.unique_counts([2, 1, 2]).counts.tolist() == [1, 2]
    assert nr.unique_inverse([[2, 1], [1, 2]]).inverse_indices.tolist() == [[1, 0], [0, 1]]
    assert nr.unique_values([2, 1]).tolist() == [1, 2]
    assert nr.lexsort(([1, 2, 1], [3, 3, 1])).tolist() == [2, 0, 1]
    assert nr.isin([1, 2, 3], [2, 3]).tolist() == [False, True, True] and nr.isin([1, 2, 3], [2], invert=True).tolist() == [True, False, True]
    assert nr.intersect1d([1, 3, 4], [3, 1, 2]).tolist() == [1, 3]
    assert [x.tolist() for x in nr.intersect1d([1, 3, 4], [3, 1, 2], return_indices=True)] == [[1, 3], [0, 1], [1, 0]]
    assert nr.union1d([1, 3], [2, 3]).tolist() == [1, 2, 3] and nr.setdiff1d([1, 2, 3], [2]).tolist() == [1, 3]
    assert nr.setxor1d([1, 2], [2, 3]).tolist() == [1, 3]
    with pytest.raises(NotImplementedError):
        nr.unique([[1]], axis=0)


def test_searching_and_selection():
    assert nr.flatnonzero([[0, 1], [2, 0]]).tolist() == [1, 2] and nr.argwhere([[0, 1], [2, 0]]).tolist() == [[0, 1], [1, 0]]
    assert nr.extract([True, False, True], [1, 2, 3]).tolist() == [1, 3]
    x = nr.array([1, 2, 3])
    assert nr.select([x < 2, x > 2], [[10, 10, 10], [20, 20, 20]]).tolist() == [10, 0, 20]
    assert nr.select([nr.array([True, False])], [[1, 2]], default=9).tolist() == [1, 9]
    assert nr.take_along_axis(nr.array([[3, 1], [2, 4]]), nr.array([[1], [0]]), axis=1).tolist() == [[1], [2]]
    assert nr.ravel_multi_index(([1, 2], [0, 1]), (3, 4)).tolist() == [4, 9]
    assert [a.tolist() for a in nr.unravel_index([5, 7], (3, 4))] == [[1, 1], [1, 3]] and nr.unravel_index(5, (3, 4)) == (1, 1)
    assert [a.shape for a in nr.ix_([0, 1], [2, 3, 4])] == [(2, 1), (1, 3)]


def test_in_place_helpers():
    a = nr.zeros(4, dtype="int64")
    nr.place(a, [True, False, True, False], [7, 8])
    nr.putmask(a, [False, True, False, False], 5)
    assert a.tolist() == [7, 5, 8, 0]
    b = nr.zeros((3, 3))
    nr.fill_diagonal(b, 2)
    assert b.trace() == 6.0
    c = nr.zeros(3)
    nr.copyto(c, [1, 2, 3], where=[True, False, True])
    assert c.tolist() == [1.0, 0.0, 3.0]
    d = nr.array([[3, 1], [2, 4]])
    nr.put_along_axis(d, nr.array([[0], [1]]), 9, axis=1)
    assert d.tolist() == [[9, 1], [2, 9]]


def test_bits_and_pad():
    assert nr.packbits([1, 0, 1, 1, 0, 0, 0, 1]).tolist() == [177]
    assert nr.unpackbits(nr.array([177], dtype="uint8")).tolist() == [1, 0, 1, 1, 0, 0, 0, 1]
    assert nr.pad([1, 2], 1).tolist() == [0, 1, 2, 0] and nr.pad([1, 2], (1, 2), mode="edge").tolist() == [1, 1, 2, 2, 2]
    assert nr.pad(nr.ones((2, 2)), ((1, 0), (0, 1)), constant_values=5).tolist() == [[5, 5, 5], [1, 1, 5], [1, 1, 5]]
    assert nr.pad([1, 2, 3], 2, mode="reflect").tolist() == [3, 2, 1, 2, 3, 2, 1]
    assert nr.pad([1, 2, 3], 2, mode="wrap").tolist() == [2, 3, 1, 2, 3, 1, 2]
    assert nr.pad([1, 2, 3], 1, mode="symmetric").tolist() == [1, 1, 2, 3, 3]
