"""``numers.memmap``, ``load(mmap_mode=)`` and ``open_memmap`` against NumPy."""

import pathlib

import numpy as np
import pytest

import numers as nm
from numers.lib._format_impl import open_memmap


def data(tmp_path, name="data.bin", n=24, dtype="i4"):
    path = tmp_path / name
    np.arange(n, dtype=dtype).tofile(path)
    return path


@pytest.mark.parametrize("kwargs", [
    {"dtype": "i4"},
    {"dtype": "i4", "shape": (4, 6)},
    {"dtype": "i4", "shape": (4, 6), "order": "F"},
    {"dtype": "i4", "shape": 5, "offset": 8},
    {"dtype": "i2", "offset": 4, "mode": "r"},
    {},
    {"dtype": "f4", "shape": (2, 3), "mode": "c"},
    {"dtype": "i4", "shape": (0, 3), "mode": "r"},
])
def test_reads_like_numpy(tmp_path, kwargs):
    path = data(tmp_path)
    ours, theirs = nm.memmap(path, **kwargs), np.memmap(path, **kwargs)
    assert isinstance(ours, nm.memmap) and isinstance(ours, nm.ndarray)
    assert (ours.shape, ours.dtype.name) == (theirs.shape, theirs.dtype.name)
    assert ours.strides == theirs.strides or ours.size == 0
    assert ours.tolist() == theirs.tolist()
    assert (ours.mode, ours.offset) == (theirs.mode, theirs.offset)
    assert ours.filename == theirs.filename
    assert ours.flags.writeable == theirs.flags.writeable


@pytest.mark.parametrize("mode", ["r+", "w+", "c", "r"])
def test_writes_like_numpy(tmp_path, mode):
    results = []
    for mod, name in ((nm, "ours"), (np, "theirs")):
        path = data(tmp_path, name)
        m = mod.memmap(path, dtype="i4", mode=mode, shape=(4, 6))
        try:
            row = m[1]
            assert isinstance(row, mod.memmap) and row.mode == m.mode
            row[2] = 99
            m[2:, ::2] += 1
            m.T[0, 0] = -1
            m.reshape(-1)[-1] = 7
            m.flush()
            error = None
        except ValueError as e:
            error = str(e)
        results.append((error, m.tolist(), path.read_bytes()))
    assert results[0] == results[1]


def test_views_keep_the_file(tmp_path):
    path = data(tmp_path)
    m = nm.memmap(path, dtype="i4", mode="r+", offset=4, shape=(2, 3))
    for view in (m[0], m[:, 1:], m.T, m.ravel(), m.reshape(3, 2), m.view("u4"), m.swapaxes(0, 1)):
        assert isinstance(view, nm.memmap)
        assert (view.filename, view.offset, view.mode) == (path, 4, "r+")
    for copy in (m + 1, m.copy(), m[[0, 1]], m[m > 2], m.astype("f8"), m.view(nm.ndarray)):
        assert not isinstance(copy, nm.memmap)
    row = m[1]
    del m
    row[0] = 123
    row.flush()
    assert np.fromfile(path, dtype="i4")[4] == 123


def test_read_only(tmp_path):
    path = data(tmp_path)
    m = nm.memmap(path, dtype="i4", mode="r")
    with pytest.raises(ValueError):
        m[0] = 1
    with pytest.raises(ValueError):
        m.flags.writeable = True
    with pytest.raises(ValueError):
        m[2:].setflags(write=True)
    assert not m.flags.owndata


def test_file_objects_and_new_files(tmp_path):
    path = tmp_path / "new.bin"
    m = nm.memmap(str(path), dtype="f8", mode="w+", shape=(3, 2))
    assert m.tolist() == [[0, 0]] * 3 and path.stat().st_size == 48
    with open(path, "r+b") as f:
        f.write(np.float64(2.5).tobytes())
        again = nm.memmap(f, dtype="f8")
    assert again[0] == 2.5 and again.filename == str(path)
    # A file that is too short grows.
    big = nm.memmap(path, dtype="f8", mode="r+", shape=(10,))
    assert big[0] == 2.5 and path.stat().st_size == 80


@pytest.mark.parametrize("kwargs", [
    {"mode": "x"},
    {"mode": "w+"},
    {"mode": "r", "shape": (100,)},
    {"dtype": "i8", "offset": 0, "mode": "r", "shape": None, "name": "odd"},
    {"mode": "r", "name": "empty"},
])
def test_errors(tmp_path, kwargs):
    name = kwargs.pop("name", "data")
    path = tmp_path / name
    path.write_bytes({"empty": b"", "odd": b"abc"}.get(name, bytes(16)))
    with pytest.raises(ValueError):
        np.memmap(path, **kwargs)
    with pytest.raises(ValueError):
        nm.memmap(path, **kwargs)


def test_load_mmap_mode(tmp_path):
    path = tmp_path / "a.npy"
    np.save(path, np.asfortranarray(np.arange(12.0).reshape(3, 4)))
    ours, theirs = nm.load(path, mmap_mode="r"), np.load(path, mmap_mode="r")
    assert isinstance(ours, nm.memmap)
    assert (ours.shape, ours.strides, ours.offset, ours.mode) == (theirs.shape, theirs.strides, theirs.offset, "r")
    assert ours.tolist() == theirs.tolist()
    m = nm.load(str(path), mmap_mode="r+")
    m[0, 0] = -5
    m.flush()
    assert np.load(path)[0, 0] == -5
    for mod in (np, nm):
        with open(path, "rb") as f, pytest.raises(ValueError):
            mod.load(f, mmap_mode="r")
    nm.savez(tmp_path / "c.npz", x=nm.arange(3))
    assert nm.load(tmp_path / "c.npz", mmap_mode="r")["x"].tolist() == [0, 1, 2]


@pytest.mark.parametrize("version", [None, (1, 0), (2, 0), (3, 0)])
@pytest.mark.parametrize("fortran", [False, True])
def test_open_memmap(tmp_path, version, fortran):
    ours, theirs = tmp_path / "ours.npy", tmp_path / "theirs.npy"
    for path, open_ in ((ours, open_memmap), (theirs, np.lib.format.open_memmap)):
        m = open_(path, mode="w+", dtype="i4", shape=(3, 4), fortran_order=fortran, version=version)
        m[1] = [1, 2, 3, 4]
        m.flush()
        del m
    assert ours.read_bytes() == theirs.read_bytes()
    again = open_memmap(ours, mode="r")
    assert again.tolist() == np.load(theirs).tolist() and not again.flags.writeable


def test_open_memmap_errors(tmp_path):
    with pytest.raises(ValueError):
        open_memmap(tmp_path / "a.npy", mode="w+", shape=(2,), version=(4, 0))
    with open(tmp_path / "b.npy", "w+b") as f, pytest.raises(ValueError):
        open_memmap(f)
    (tmp_path / "c.npy").write_bytes(b"not an npy file")
    with pytest.raises(ValueError):
        open_memmap(tmp_path / "c.npy", mode="r")
    assert isinstance(pathlib.Path(open_memmap(tmp_path / "d.npy", "w+", "f8", (2,)).filename), pathlib.Path)
