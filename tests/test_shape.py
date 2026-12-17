"""Joining, splitting and rearranging (expected values checked against NumPy 2.x)."""

import pytest

import numers as nr


def X():
    return nr.arange(12).reshape(3, 4)


def test_join():
    assert nr.concatenate([X(), X()]).shape == (6, 4) and nr.concatenate([X(), X()], axis=1).shape == (3, 8)
    assert nr.concatenate([[1], [2, 3]], axis=None).tolist() == [1, 2, 3]
    assert nr.concatenate([[1], [2]], dtype="float32").dtype == nr.float32
    assert nr.stack([[1, 2], [3, 4]], axis=1).tolist() == [[1, 3], [2, 4]]
    assert nr.vstack([[1, 2], [3, 4]]).tolist() == [[1, 2], [3, 4]] and nr.hstack([[1, 2], [3]]).tolist() == [1, 2, 3]
    assert nr.dstack([[1, 2], [3, 4]]).tolist() == [[[1, 3], [2, 4]]]
    assert nr.column_stack([[1, 2], [3, 4]]).tolist() == [[1, 3], [2, 4]]
    out = nr.zeros(3, dtype="int64")
    assert nr.concatenate([[1], [2, 3]], out=out) is out and out.tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        nr.concatenate([[1, 2], [[3]]])


def test_split():
    assert [p.tolist() for p in nr.split(nr.arange(6), 3)] == [[0, 1], [2, 3], [4, 5]]
    assert [p.tolist() for p in nr.split(nr.arange(6), [1, 4])] == [[0], [1, 2, 3], [4, 5]]
    assert [p.size for p in nr.array_split(nr.arange(7), 3)] == [3, 2, 2]
    with pytest.raises(ValueError, match="equal division"):
        nr.split(nr.arange(7), 3)
    a = X()
    assert [p.shape for p in nr.hsplit(a, 2)] == [(3, 2), (3, 2)] and nr.hsplit(a, 2)[0].base is not None
    assert [p.shape for p in nr.vsplit(a, [1])] == [(1, 4), (2, 4)]
    assert [p.tolist() for p in nr.unstack(X())][2] == [8, 9, 10, 11]


def test_views_and_rearranging():
    assert nr.atleast_2d([1, 2]).shape == (1, 2) and nr.atleast_3d(5).shape == (1, 1, 1)
    assert [x.shape for x in nr.atleast_1d(1, [2])] == [(1,), (1,)]
    assert nr.expand_dims([1, 2], (0, 2)).shape == (1, 2, 1)
    assert nr.moveaxis(nr.ones((2, 3, 4)), 0, -1).shape == (3, 4, 2) and nr.rollaxis(nr.ones((2, 3, 4)), 2).shape == (4, 2, 3)
    a = X()
    assert nr.flip(a).base is not None and nr.flip(a)[0].tolist() == [11, 10, 9, 8]
    assert nr.fliplr(a)[0].tolist() == [3, 2, 1, 0] and nr.flipud(a)[0].tolist() == [8, 9, 10, 11]
    assert nr.rot90(a).tolist()[0] == [3, 7, 11]
    b = nr.broadcast_to([1, 2], (2, 2))
    assert b.tolist() == [[1, 2], [1, 2]] and not b.flags.writeable
    x, y = nr.broadcast_arrays([1, 2], [[1], [2]])
    assert x.shape == y.shape == (2, 2)
    assert nr.roll(nr.arange(5), 2).tolist() == [3, 4, 0, 1, 2] and nr.roll(X(), 1, axis=1)[0].tolist() == [3, 0, 1, 2]
    assert nr.tile([1, 2], 2).tolist() == [1, 2, 1, 2] and nr.tile([1, 2], (2, 2)).shape == (2, 4)


def test_edit():
    assert nr.append([1, 2], [[3]]).tolist() == [1, 2, 3] and nr.append(X(), X(), axis=0).shape == (6, 4)
    assert nr.delete(nr.arange(5), [0, 2]).tolist() == [1, 3, 4] and nr.delete(X(), 1, axis=1).shape == (3, 3)
    assert nr.delete(nr.arange(6), slice(None, None, 2)).tolist() == [1, 3, 5]
    assert nr.insert(nr.arange(4), 1, 9).tolist() == [0, 9, 1, 2, 3]
    assert nr.insert(nr.arange(4), [1, 3], [8, 9]).tolist() == [0, 8, 1, 2, 9, 3]
    assert nr.insert(X(), 1, 0, axis=1)[0].tolist() == [0, 0, 1, 2, 3]
    assert nr.resize([1, 2, 3], (2, 4)).tolist() == [[1, 2, 3, 1], [2, 3, 1, 2]]
    assert nr.trim_zeros(nr.array([0, 0, 1, 2, 0])).tolist() == [1, 2]
    assert nr.trim_zeros(nr.array([0, 1, 0]), "f").tolist() == [1, 0]


def test_where():
    assert nr.where([True, False], [1, 2], [3, 4]).tolist() == [1, 4]
    assert nr.where(X() > 5, X(), -1.5)[1].tolist() == [-1.5, -1.5, 6.0, 7.0]
    assert nr.where([0, 1, 2])[0].tolist() == [1, 2]
    assert nr.where([True, False], 1, 2.5).tolist() == [1.0, 2.5]
