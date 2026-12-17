"""File I/O (expected values checked against NumPy 2.x; .npy/.npz files are NumPy's formats)."""

import io

import pytest

import numers as nr


def test_npy_npz(tmp_path):
    a = nr.arange(6.0).reshape(2, 3)
    nr.save(tmp_path / "a", a)
    assert (tmp_path / "a.npy").read_bytes().startswith(b"\x93NUMPY")
    assert nr.load(tmp_path / "a.npy").tolist() == a.tolist()
    nr.savez(tmp_path / "z", a, y=nr.arange(3, dtype="int16"))
    with nr.load(tmp_path / "z.npz") as z:
        assert sorted(z.files) == ["arr_0", "y"] and z["y"].dtype == nr.int16
    buf = io.BytesIO()
    nr.savez_compressed(buf, q=nr.ones(2))
    buf.seek(0)
    assert nr.load(buf)["q"].tolist() == [1.0, 1.0]
    with pytest.raises(ValueError, match="allow_pickle"):
        nr.load(io.BytesIO(b"not an array"))


def test_text():
    txt = "# hi\n1 2 3\n4 5 6\n"
    assert nr.loadtxt(io.StringIO(txt)).tolist() == [[1, 2, 3], [4, 5, 6]]
    r = nr.loadtxt(io.StringIO(txt), usecols=(0, 2), dtype=int)
    assert r.tolist() == [[1, 3], [4, 6]] and r.dtype == nr.int64
    assert nr.loadtxt(["1,2", "3,4"], delimiter=",", unpack=True).tolist() == [[1.0, 3.0], [2.0, 4.0]]
    g = nr.genfromtxt(io.StringIO("1,,3\n4,5,x"), delimiter=",")
    assert str(g.tolist()) == "[[1.0, nan, 3.0], [4.0, 5.0, nan]]"
    assert nr.genfromtxt(io.StringIO("1,,3"), delimiter=",", filling_values=0).tolist() == [1.0, 0.0, 3.0]
    s = io.StringIO()
    nr.savetxt(s, nr.array([[1.5, 2], [3, 4]]), fmt="%.2f", delimiter=",", header="h")
    assert s.getvalue() == "# h\n1.50,2.00\n3.00,4.00\n"
    b = io.BytesIO()
    nr.savetxt(b, nr.array([1, 2]), fmt="%d")
    assert b.getvalue() == b"1\n2\n"
    with pytest.raises(ValueError):
        nr.loadtxt(io.StringIO("1 x"))


def test_binary(tmp_path):
    assert nr.fromstring("1 2 3", dtype=int, sep=" ").tolist() == [1, 2, 3]
    assert nr.frombuffer(b"\x01\x02\x03\x04", dtype="uint16").tolist() == [513, 1027]
    assert nr.frombuffer(b"\x01\x02\x03", dtype="uint8", count=2, offset=1).tolist() == [2, 3]
    buf = bytearray(8)
    f = nr.frombuffer(buf, dtype="int32")
    f[1] = 7
    assert buf == bytearray(b"\x00\x00\x00\x00\x07\x00\x00\x00") and f.base is buf
    assert not nr.frombuffer(b"ab", dtype="uint8").flags.writeable
    with pytest.raises(ValueError, match="multiple of element size"):
        nr.frombuffer(b"abc", dtype="uint16")
    nr.arange(3, dtype="int32").tofile(tmp_path / "t.bin")
    assert nr.fromfile(tmp_path / "t.bin", dtype="int32").tolist() == [0, 1, 2]
