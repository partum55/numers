"""Creation functions (expected values checked against NumPy 2.x)."""

import pytest

import numers as nr


def test_like():
    assert nr.zeros_like([[1, 2]]).tolist() == [[0, 0]] and nr.ones_like(nr.arange(3.0)).tolist() == [1.0, 1.0, 1.0]
    assert nr.full_like([1, 2], 2.5).tolist() == [2, 2]
    assert nr.full_like([1, 2], 7, dtype="float32").dtype == nr.float32
    assert nr.empty_like([1, 2], shape=(2, 3)).shape == (2, 3)
    assert nr.zeros_like(nr.ones((2, 3)).T).strides == (8, 24)


def test_spaces():
    assert nr.linspace(0, 1, 5).tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    r, step = nr.linspace(0, 1, 4, endpoint=False, retstep=True)
    assert r.tolist() == [0.0, 0.25, 0.5, 0.75] and step == 0.25
    assert nr.linspace(0, 10, 3, dtype=int).tolist() == [0, 5, 10]
    assert nr.logspace(0, 2, 3).tolist() == [1.0, 10.0, 100.0] and nr.logspace(0, 3, 4, base=2).tolist() == [1, 2, 4, 8]
    assert nr.geomspace(1, 1000, 4).tolist() == pytest.approx([1.0, 10.0, 100.0, 1000.0])
    with pytest.raises(ValueError, match="cannot include zero"):
        nr.geomspace(0, 1, 3)


def test_matrices():
    assert nr.eye(3, k=1).tolist() == [[0, 1, 0], [0, 0, 1], [0, 0, 0]] and nr.eye(2, 3, dtype=int).dtype == nr.int64
    assert nr.identity(2).tolist() == [[1.0, 0.0], [0.0, 1.0]] and nr.tri(3, k=-1)[2].tolist() == [1, 1, 0]
    assert nr.tril(nr.ones((3, 3)))[0].tolist() == [1, 0, 0]
    assert nr.triu(nr.arange(9).reshape(3, 3), 1).tolist() == [[0, 1, 2], [0, 0, 5], [0, 0, 0]]
    assert nr.diag([1, 2]).tolist() == [[1, 0], [0, 2]] and nr.diag(nr.arange(9).reshape(3, 3), 1).tolist() == [1, 5]
    assert nr.diagflat([[1, 2]]).tolist() == [[1, 0], [0, 2]]
    assert nr.vander([1, 2, 3]).tolist() == [[1, 1, 1], [4, 2, 1], [9, 3, 1]]
    assert nr.vander([1, 2, 3], 2, increasing=True).tolist() == [[1, 1], [1, 2], [1, 3]]


def test_grids_and_indices():
    x, y = nr.meshgrid([1, 2], [3, 4, 5])
    assert x.shape == (3, 2) and y[:, 0].tolist() == [3, 4, 5]
    x, y = nr.meshgrid([1, 2], [3, 4, 5], indexing="ij", sparse=True)
    assert (x.shape, y.shape) == ((2, 1), (1, 3))
    assert nr.indices((2, 3)).shape == (2, 2, 3) and [a.shape for a in nr.indices((2, 2), sparse=True)] == [(2, 1), (1, 2)]
    r, c = nr.tril_indices(3)
    assert r.tolist() == [0, 1, 1, 2, 2, 2] and c.tolist() == [0, 0, 1, 0, 1, 2]
    assert nr.triu_indices(3, 1)[1].tolist() == [1, 2, 2] and nr.tril_indices_from(nr.ones((2, 2)))[0].tolist() == [0, 1, 1]
    assert [a.tolist() for a in nr.diag_indices(2)] == [[0, 1], [0, 1]]
    assert nr.diag_indices_from(nr.ones((3, 3)))[0].tolist() == [0, 1, 2]


def test_windows_and_callables():
    assert nr.hanning(4).tolist() == pytest.approx([0.0, 0.75, 0.75, 0.0])
    assert nr.bartlett(5).tolist() == [0.0, 0.5, 1.0, 0.5, 0.0]
    assert nr.blackman(3).tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)
    assert nr.hamming(3).tolist() == pytest.approx([0.08, 1.0, 0.08]) and nr.kaiser(4, 5.0)[0] == pytest.approx(0.03671089)
    assert nr.fromfunction(lambda i, j: i + j, (2, 3)).tolist() == [[0, 1, 2], [1, 2, 3]]
    f = nr.fromiter(range(5), dtype="int8", count=3)
    assert f.tolist() == [0, 1, 2] and f.dtype == nr.int8
