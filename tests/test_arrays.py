"""``getfield``/``setfield``/``dump``/``dumps``, ``like=`` and ``register_as_ndarray``, compared with NumPy."""

import io
import pickle

import numers
import numpy
import pytest

RECORDS = [("x", "<i4"), ("y", "<f8"), ("z", "S2")]


def both(make):
    return make(numers), make(numpy)


def same(ours, theirs):
    assert ours.dtype.str == theirs.dtype.str
    assert ours.shape == theirs.shape
    assert ours.tobytes() == theirs.tobytes()


def outcome(f):
    try:
        return f()
    except Exception as e:
        return type(e).__name__, str(e)


SOURCES = {
    "ints": lambda m: m.arange(6, dtype="i4").reshape(2, 3),
    "transposed": lambda m: m.arange(6, dtype="i4").reshape(2, 3).T,
    "complex": lambda m: m.array([1 + 2j, 3 - 4j]),
    "records": lambda m: m.array([(1, 2.5, b"ab"), (7, -1.0, b"c")], dtype=RECORDS),
    "scalar": lambda m: m.array(5),
    "empty": lambda m: m.zeros((0, 3), dtype="i4"),
}


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("dtype", ["i1", "<i2", "<i4", "<f8", "S2", "V3"])
@pytest.mark.parametrize("offset", [0, 1, 2, 4, 8, -1])
def test_getfield(source, dtype, offset):
    ours, theirs = both(SOURCES[source])
    got, want = outcome(lambda: ours.getfield(dtype, offset)), outcome(lambda: theirs.getfield(dtype, offset))
    if isinstance(want, tuple):
        assert got == want
    else:
        same(got, want)


def test_getfield_is_a_view_where_it_can_be():
    a = numers.zeros(3, dtype="i4")
    high = a.getfield("i2", 2)
    high[1] = 1
    assert a.tolist() == [0, 65536, 0]
    low = a.getfield("i2", offset=1)  # unaligned: a copy, which refuses writes rather than losing them
    with pytest.raises(ValueError):
        low[0] = 1


@pytest.mark.parametrize("source, val, dtype, offset", [
    ("ints", 7, "i2", 0), ("ints", [1, 2, 3], "i2", 2), ("ints", 3.9, "i2", 1), ("ints", 100000, "i2", 0),
    ("ints", [1, 2], "i2", 0), ("ints", 1, "i8", 0), ("ints", 1, "i2", 3), ("ints", 1, "i2", -1),
    ("complex", 9, "f8", 8), ("records", 5, "<i2", 0), ("records", 2.5, "<f8", 4), ("scalar", 3, "i1", 1),
    ("empty", 1, "i2", 0),
])
def test_setfield(source, val, dtype, offset):
    ours, theirs = both(SOURCES[source])
    got = outcome(lambda: ours.setfield(val, dtype, offset))
    assert got == outcome(lambda: theirs.setfield(val, dtype, offset))
    same(ours, theirs)


def test_setfield_of_itself_and_of_read_only_arrays():
    ours, theirs = both(SOURCES["ints"])
    ours.setfield(ours[::-1], "i4")
    theirs.setfield(theirs[::-1], "i4")
    same(ours, theirs)
    ours.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        ours.setfield(1, "i2")


@pytest.mark.parametrize("scalar, dtype, offset", [
    (("float64", 1.5), "i4", 4), (("float64", 1.5), "i4", 8), (("complex128", 1 + 2j), "f8", 8),
    (("int64", 5), "i8", 0), (("float32", 2), "i2", -1),
])
def test_scalar_getfield(scalar, dtype, offset):
    ours, theirs = both(lambda m: getattr(m, scalar[0])(scalar[1]))
    got, want = outcome(lambda: ours.getfield(dtype, offset)), outcome(lambda: theirs.getfield(dtype, offset))
    if isinstance(want, tuple):
        assert got == want
    else:
        assert type(got).__name__ == type(want).__name__
        assert got == want


def test_scalar_setfield():
    ours, theirs = both(lambda m: m.float64(1.5))
    assert outcome(lambda: ours.setfield(0, "i4", 4)) == outcome(lambda: theirs.setfield(0, "i4", 4))
    assert ours == 1.5
    record = SOURCES["records"](numers)[0]
    record.setfield(9, "<i4")
    assert record["x"] == 9


def test_masked_getfield_and_ctypes():
    ours, theirs = both(lambda m: m.ma.array([1, 2, 3], mask=[0, 1, 0], dtype="i4"))
    got, want = ours.getfield("i2"), theirs.getfield("i2")
    assert type(got).__name__ == "MaskedArray"
    assert got.tolist() == want.tolist()
    assert ours.ctypes.data == ours.data.ctypes.data
    assert list(ours.ctypes.shape) == list(theirs.ctypes.shape)
    assert list(ours.ctypes.strides) == list(theirs.ctypes.strides)


@pytest.mark.parametrize("make", [
    lambda m: m.arange(6, dtype="i4").reshape(2, 3),
    lambda m: m.array([(1, 2.5, b"ab")], dtype=RECORDS),
    lambda m: m.float32(2),
    lambda m: m.int8(-3),
])
def test_dump_and_dumps(make, tmp_path):
    ours = make(numers)
    back = pickle.loads(ours.dumps())
    assert type(back) is type(ours)
    assert back.dtype == ours.dtype
    assert back.tolist() == ours.tolist()
    assert ours.dumps()[:2] == make(numpy).dumps()[:2]  # protocol 2
    for target in (tmp_path / "a", str(tmp_path / "b")):
        ours.dump(target)
        with open(target, "rb") as f:
            assert pickle.load(f).tolist() == ours.tolist()
    buffer = io.BytesIO()
    ours.dump(buffer)
    assert pickle.loads(buffer.getvalue()).tolist() == ours.tolist()


def test_masked_dumps():
    a = numers.ma.array([1, 2], mask=[0, 1])
    assert pickle.loads(a.dumps()).tolist() == [1, None]


LIKE = {
    "array": (((1, 2),), {}),
    "asarray": (((1, 2),), {}),
    "asanyarray": (((1, 2),), {}),
    "ascontiguousarray": (((2, 3),), {}),
    "asfortranarray": (((2, 3),), {}),
    "require": (([[1, 2]],), {"requirements": ["F"]}),
    "empty": ((0,), {}),
    "full": (((2,), 3), {}),
    "ones": ((2,), {"dtype": "i4"}),
    "zeros": ((2,), {"order": "F"}),
    "arange": ((1, 7, 2), {}),
    "frombuffer": ((b"\x00" * 8,), {"dtype": "i4", "count": 1, "offset": 4}),
    "fromiter": ((range(3),), {"dtype": int}),
    "fromstring": (("1,2",), {"dtype": int, "sep": ","}),
    "fromfunction": ((lambda i, j: i + j, (2, 2)), {}),
    "eye": ((2,), {"M": 3, "k": 1}),
    "identity": ((2,), {"dtype": "i4"}),
    "tri": ((3,), {"k": -1}),
    "loadtxt": ((["0 1", "2 3"],), {}),
    "genfromtxt": ((["1,2"],), {"delimiter": ","}),
}


class Duck:
    def __init__(self):
        self.calls = []

    def __array_function__(self, func, types, args, kwargs):
        self.calls.append((func, types, args, kwargs))
        return "made"


class Refuses:
    def __array_function__(self, func, types, args, kwargs):
        return NotImplemented


class Sub(numers.Array):
    def __array_function__(self, func, types, args, kwargs):
        return super().__array_function__(func, types, args, kwargs).view(Sub)


@pytest.mark.parametrize("name", LIKE)
def test_like(name):
    args, kwargs = LIKE[name]
    func = getattr(numers, name)
    plain = func(*args, **kwargs)
    for like in (None, numers.array(1), numers.ma.array([1]), numers.matrix([1])):
        got = func(*args, **kwargs, like=like)
        assert type(got) is numers.Array
        assert got.shape == plain.shape
        assert got.dtype == plain.dtype
        assert got.tolist() == plain.tolist()

    duck = Duck()
    assert func(*args, **kwargs, like=duck) == "made"
    [(called, types, passed, named)] = duck.calls
    assert called is func
    assert list(types) == [Duck]
    assert set(named) <= set(kwargs)  # as NumPy, only what was passed, never the defaults
    # what was passed on makes the same array
    assert called(*passed, **named).tolist() == plain.tolist()

    sub = func(*args, **kwargs, like=numers.array(1).view(Sub))
    assert type(sub) is Sub
    assert sub.shape == plain.shape

    for bad in (1, [1], object(), numers.float64(1)):
        message = outcome(lambda bad=bad: numpy.zeros(1, like=1 if bad.__class__ is numers.float64 else bad))
        assert outcome(lambda bad=bad: func(*args, **kwargs, like=bad)) == message
    with pytest.raises(TypeError, match="no implementation found for 'numers." + name):
        func(*args, **kwargs, like=Refuses())


def test_like_fromfile(tmp_path):
    path = tmp_path / "data"
    numers.arange(3.0).tofile(path)
    assert numers.fromfile(path, like=numers.array(1)).tolist() == [0.0, 1.0, 2.0]
    assert numers.fromfile(path, like=Duck()) == "made"


def test_like_of_a_numpy_array_makes_a_numpy_array():
    got = numers.zeros(2, dtype=numers.int8, like=numpy.array(1))
    assert type(got) is numpy.ndarray
    assert got.dtype == numpy.int8
    assert type(numpy.zeros(2, like=numers.array(1))) is numers.Array


@pytest.fixture
def registered():
    was = isinstance(numers.array(1), numpy.ndarray)  # the whole suite may run with the switch on
    numers.register_as_ndarray()
    yield
    numers.register_as_ndarray(was)


def test_register_as_ndarray_and_undo():
    was = isinstance(numers.array(1), numpy.ndarray)
    arrays = [numers.array([1, 2]), numers.ma.array([1, 2], mask=[0, 1]), numers.matrix([[1, 2]])]
    numers.register_as_ndarray()
    numers.register_as_ndarray()  # twice is as once
    try:
        for a in arrays:
            assert isinstance(a, numpy.ndarray)
            assert isinstance(a, numers.Array)
            assert isinstance(a, type(a))
            assert issubclass(type(a), numers.Array)
        assert isinstance(arrays[1], numers.ma.MaskedArray)
        assert not isinstance(arrays[0], numers.ma.MaskedArray)
        assert not isinstance(numers.float64(1), numpy.ndarray)
        assert type(arrays[0]) is numers.Array
    finally:
        numers.register_as_ndarray(False)
    assert not isinstance(arrays[0], numpy.ndarray)
    assert arrays[0].__class__ is numers.Array
    numers.register_as_ndarray(False)  # undoing twice is fine
    numers.register_as_ndarray(was)


def test_registered_arrays_in_numpy(registered):
    a, b = numers.arange(4.0), numpy.arange(4.0)
    for f in (lambda: numpy.add(a, a), lambda: numpy.sum(a), lambda: numpy.concatenate([a, a]),
              lambda: numpy.dot(a, a), lambda: numpy.stack([a, a])):
        f()
    assert type(numpy.add(a, a)) is numers.Array  # still numers' own result
    assert numpy.add(a, b).tolist() == [0.0, 2.0, 4.0, 6.0]
    assert numpy.asarray(a).tolist() == b.tolist()
    numpy.testing.assert_array_equal(a, b)
    # A real ndarray is still required where C code asks for one: an error, not a crash.
    with pytest.raises(TypeError):
        numpy.ndarray.sum(a)


def test_registered_masked_records(registered):
    a = numers.ma.array([(1, 2.0)], dtype=[("x", "i4"), ("y", "f8")])
    assert a["x"].tolist() == [1]
    assert pickle.loads(pickle.dumps(a)).tolist() == a.tolist()


def test_importing_numers_does_not_import_numpy():
    import subprocess
    import sys

    code = ("import sys, numers; a = numers.zeros(2, like=numers.ones(1)); a.dumps(); a.getfield('i4'); "
            "numers.register_as_ndarray(False); assert 'numpy' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("file", [1, 1.5, None])
def test_dump_takes_no_file_descriptor(file):
    ours, theirs = both(lambda m: m.arange(3))
    for a in (ours, theirs, *both(lambda m: m.float64(1))):
        with pytest.raises(TypeError):
            a.dump(file)


def test_dump_and_dumps_protocol():
    ours, theirs = both(lambda m: m.arange(2))
    for protocol in (2, 4):
        assert ours.dumps(protocol=protocol)[:2] == theirs.dumps(protocol=protocol)[:2]
        assert ours.dumps(protocol)[:2] == theirs.dumps(protocol)[:2]
        buffer = io.BytesIO()
        ours.dump(buffer, protocol=protocol)
        assert buffer.getvalue() == ours.dumps(protocol)
    for scalar in both(lambda m: m.float64(1)):  # NumPy's scalars take no protocol
        with pytest.raises(TypeError):
            scalar.dumps(protocol=4)


def test_setfield_of_a_huge_read_only_view():
    a = numers.broadcast_to(numers.zeros(1, "i4"), (10**12,))  # would not fit in memory if copied
    with pytest.raises(ValueError, match="read-only"):
        a.setfield(1, "i2")


@pytest.mark.parametrize("val", [
    7, [1, 2, 3], [[[4, 5, 6]]], [[1], [2]], [1, 2], 2.9, "12", "abc", None,
])
def test_setfield_broadcasts_as_assignment_does(val):
    ours, theirs = both(SOURCES["ints"])
    got = outcome(lambda: ours.setfield(val, "i2", 2))
    want = outcome(lambda: theirs.setfield(val, "i2", 2))
    assert (got and got[0]) == (want and want[0])
    same(ours, theirs)


def test_setfield_of_an_array_of_another_dtype():
    ours, theirs = both(SOURCES["ints"])
    ours.setfield(numers.array([1.5, 2.5, 3.5]), "i2", 2)
    theirs.setfield(numpy.array([1.5, 2.5, 3.5]), "i2", 2)
    same(ours, theirs)


@pytest.mark.parametrize("mask", [[0, 1, 0], None])
def test_masked_getfield_shares_the_mask(mask):
    def run(m):
        x = m.ma.array([1, 2, 3], mask=m.ma.nomask if mask is None else mask, dtype="i4")
        y = x.getfield("i2")
        y[1] = 5
        written = x.tolist()
        y[0] = m.ma.masked
        return written, x.tolist(), y.tolist()

    assert run(numers) == run(numpy)


@pytest.mark.parametrize("call", [
    lambda m: numpy.matrix(m.arange(6.0).reshape(2, 3)),
    lambda m: numpy.asmatrix(m.arange(6.0).reshape(2, 3)),
    lambda m: numpy.bmat([[m.arange(2.0).reshape(1, 2)]]),
    lambda m: numpy.matrix(m.matrix([[1.0, 2]])),
    lambda m: numpy.matrix(m.ma.array([[1.0, 2]], mask=[[0, 1]])),
    lambda m: numpy.ma.dot(m.arange(6.0).reshape(2, 3), m.arange(6.0).reshape(3, 2)),
    lambda m: numpy.ma.power(m.arange(3.0), 2),
    lambda m: numpy.rec.array(m.array([(1, 2.0)], dtype=[("x", "i4"), ("y", "f8")])),
    lambda m: m.arange(3).view(numpy.ndarray),
    lambda m: m.ma.array([1, 2], mask=[0, 1]).view(numpy.ndarray),
])
def test_registered_arrays_give_numpy_its_classes(registered, call):
    got, want = call(numers), call(numpy)
    assert type(got) is type(want)
    assert got.tolist() == want.tolist()


def test_view_as_a_numpy_class_shares_the_data(registered):
    a = numers.arange(3)
    numpy.asmatrix(a)[0, 1] = 9
    assert a.tolist() == [0, 9, 2]
