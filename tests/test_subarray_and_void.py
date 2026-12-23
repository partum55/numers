"""Subarray dtypes on their own, raw bytes and records where they met code for numbers only."""

import numers
import numpy
import pytest


def same(source):
    want = eval(source, {"np": numpy})
    got = eval(source, {"np": numers})
    assert repr(got).replace("numers.", "np.") == repr(want)


@pytest.mark.parametrize("source", [
    'np.array([1, 2], dtype=("i4", (2,)))',
    'np.array(np.array([1, 2]), dtype="(2,)i4")',
    'np.array([1, 2]).astype("2i4")',
    'np.concatenate([np.array([1]), np.array([2])], dtype="S")',
    'np.array([1, 2, 3]).astype("V4")',
    'np.array([np.uint8(1)], dtype="V4")',
    'np.ones(2, dtype="V3")',
    'np.zeros(3, "V2").astype(bool)',
    'np.count_nonzero(np.array([["", "a"], ["b", ""]]), axis=0)',
    'np.nonzero(np.array([(0, 0), (1, 0)], dtype="i4,i4"))',
    'np.result_type(np.uint16, np.int8, np.float16)',
    'np.result_type(2**64, np.int8)',
    'np.can_cast("i4", "V8")',
    'np.dtype(np.zeros(1, "i4,i4").dtype.fields)',
    'np.bytes_("abc")',
])
def test_as_numpy(source):
    same(source)


@pytest.mark.parametrize("source, error", [
    ('np.dtype("(2)f4")', TypeError),
    ('np.eye(2, dtype="V3")', TypeError),
    ('np.logical_not(np.zeros(2, "V2"))', TypeError),
    ('np.zeros(2) == np.zeros(2, "i4,i4")', TypeError),
    ('np.can_cast("i4", None)', TypeError),
    ('np.array(["a"]).__setitem__(0, type("Bad", (), {"__getitem__": lambda s, i: None, "__len__": lambda s: 1 // 0})())',
     ValueError),
])
def test_refused(source, error):
    with pytest.raises(error):
        eval(source, {"np": numers})


def test_record_flags_and_pickle():
    a = numers.zeros(2, "i4,i4")
    assert a[0].flags.writeable
    a.flags.writeable = False
    assert not a[0].flags.writeable
    b = numers.ones(2, ">M8[s]")
    assert numers.ones(2, ">i4").__reduce__()[1][1] == "<i4" and b.dtype.byteorder == ">"


@pytest.mark.parametrize("source", [
    'np.frombuffer(bytes(range(24)), "(3,)i4")',
    'np.frombuffer(bytes(range(24)), "(3,)i4", count=1, offset=4)',
    'np.frombuffer(b"", dtype=[], count=2)',
    'np.fromiter([[1, 2], [3, 4]], "(2,)i")',
    'np.zeros_like(np.zeros(2), dtype="(3,)i4")',
    'np.array("abc", "c")',
    'np.array([["ab"], ["cd"]], "c")',
    'np.array(np.float64(1.5), "m8[s]")',
    'np.can_cast([("f0", "i4,i4", (2,))], "i4", casting="unsafe")',
    'np.can_cast([("f0", "(3,)i4")], "i4", casting="unsafe")',
])
def test_same_as_numpy(source):
    assert repr(eval(source, {"np": numers})) == repr(eval(source, {"np": numpy}))


def test_fromfile_subarray(tmp_path):
    path = tmp_path / "data"
    numpy.arange(25, dtype="i4").tofile(path)
    assert numers.fromfile(path, "(3,4)i4").tolist() == numpy.arange(24).reshape(2, 3, 4).tolist()
    assert numers.fromfile(path, "(10,)i4", count=1000).shape == (2, 10)


@pytest.mark.parametrize("source, error", [
    ('np.arange(2, dtype="(5,)i4")', TypeError),
    ('np.concatenate(([1], [1]), dtype="(2,)i4")', TypeError),
    ('np.fromstring("1,2", dtype="(2,)i4", sep=",")', ValueError),
    ('np.dtype("int0")', TypeError),
    ('np.putmask(np.zeros(2, bool), [True, False], np.zeros(2, "V3"))', TypeError),
])
def test_refused_as_numpy(source, error):
    with pytest.raises(error):
        eval(source, {"np": numpy})
    with pytest.raises(error):
        eval(source, {"np": numers})


def test_assignment_to_text_without_width():
    a = numers.zeros(4, [("i", int), ("s", "S0")])
    s = a["s"]
    s[:] = ["a", "b", "c", "d"]
    s[a["i"] == 0] = "hello"
    assert s.tolist() == [b""] * 4
