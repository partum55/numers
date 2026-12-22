"""Reading and converting elements in the other byte order, compared with NumPy."""

import io
import sys

import numers as nm
import numpy as np
import pytest

SWAPPED = ">" if sys.byteorder == "little" else "<"
CODES = ["i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16", "M8[s]", "m8[ms]", "U3"]


def values(code):
    if code.startswith("U"):
        return ["a", "bcd", ""]
    return [1, 2, 300]


def pair(code, data=None):
    data = values(code) if data is None else data
    return nm.array(data, dtype=SWAPPED + code), np.array(data, dtype=SWAPPED + code)


def same(a, b):
    """The same dtype (byte order included), shape, bytes and text."""
    assert a.dtype.str == b.dtype.str
    assert a.shape == b.shape
    assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("code", CODES)
def test_dtype(code):
    a, b = nm.dtype(SWAPPED + code), np.dtype(SWAPPED + code)
    for attr in ("str", "name", "byteorder", "isnative", "itemsize", "kind", "char", "num"):
        assert getattr(a, attr) == getattr(b, attr), attr
    assert (str(a), repr(a)) == (str(b), repr(b))
    native = nm.dtype(code)
    assert a != native and native != a
    assert a == nm.dtype(SWAPPED + code) and hash(a) == hash(nm.dtype(SWAPPED + code))
    for order in ("S", "<", ">", "=", "|"):
        assert a.newbyteorder(order).str == b.newbyteorder(order).str
        assert native.newbyteorder(order).str == np.dtype(code).newbyteorder(order).str
    assert a.newbyteorder() == native
    for rule in ("no", "equiv", "safe", "same_kind", "unsafe"):
        assert nm.can_cast(a, native, rule) == np.can_cast(b, np.dtype(code), rule), rule
    assert nm.promote_types(a, a).str == np.promote_types(b, b).str


@pytest.mark.parametrize("code", CODES)
def test_array(code):
    a, b = pair(code)
    same(a, b)
    assert a.tolist() == b.tolist()
    assert a.item(1) == b.item(1)
    assert a[1] == b[1]
    assert list(a) == list(b)
    assert (repr(a), str(a)) == (repr(b), str(b))
    for f in (lambda x: x[1:], lambda x: x[::-1], lambda x: x.reshape(3, 1), lambda x: x.T, lambda x: x.copy(),
              lambda x: x[[2, 0]], lambda x: x[x == x]):
        same(f(a), f(b))


@pytest.mark.parametrize("code", CODES)
def test_astype(code):
    a, b = pair(code)
    same(a.astype(code), b.astype(code))
    same(a.astype(code).astype(SWAPPED + code), b)
    same(a.astype(SWAPPED + code), b)
    if code[0] in "iufc":
        for to in ("f8", SWAPPED + "f4", SWAPPED + "c16", "i8"):
            if code[0] == "c" and "c" not in to:
                continue
            same(a.astype(to), b.astype(to))


@pytest.mark.parametrize("code", CODES)
def test_setitem(code):
    a, b = pair(code)
    value = values(code)[1]
    a[0], b[0] = value, value
    same(a, b)
    a[1:], b[1:] = a[:2], b[:2]
    same(a, b)
    a.fill(value)
    b.fill(value)
    same(a, b)


@pytest.mark.parametrize("code", CODES)
def test_buffers_and_files(code, tmp_path):
    a, b = pair(code)
    raw = b.tobytes()
    same(nm.frombuffer(raw, SWAPPED + code), np.frombuffer(raw, SWAPPED + code))
    same(nm.asarray(b), b)
    same(np.asarray(a), b)
    path = tmp_path / "raw"
    path.write_bytes(raw)
    same(nm.fromfile(path, SWAPPED + code), np.fromfile(path, SWAPPED + code))
    mine, theirs = io.BytesIO(), io.BytesIO()
    nm.save(mine, a)
    np.save(theirs, b)
    assert mine.getvalue() == theirs.getvalue()
    same(nm.load(io.BytesIO(theirs.getvalue())), b)
    np.save(tmp_path / "a.npy", b)
    same(nm.load(tmp_path / "a.npy", mmap_mode="r"), b)
    mapped = nm.memmap(path, dtype=SWAPPED + code, mode="r")
    assert mapped.tolist() == b.tolist()


@pytest.mark.parametrize("code", ["i4", "u8", "f2", "f4", "f8", "c16"])
def test_math(code):
    a, b = pair(code)
    raw = b.tobytes()
    for f in (
        lambda x: x + 1,
        lambda x: x * x,
        lambda x: -x,
        lambda x: x == x,
        lambda x: x > 1,
        lambda x: x.sum(),
        lambda x: x.mean(),
        lambda x: x.max(),
        lambda x: x.argsort(),
        lambda x: x.cumsum(),
        lambda x: x @ x,
    ):
        got, want = f(a), f(b)
        assert nm.asarray(got).dtype.str == np.asarray(want).dtype.str
        assert got.tolist() == want.tolist()
    got = nm.frombuffer(raw, SWAPPED + code) + 1
    same(got, np.frombuffer(raw, SWAPPED + code) + 1)
    for f in (
        lambda m, x: m.sqrt(x),
        lambda m, x: m.add.reduce(x),
        lambda m, x: m.sort(x),
        lambda m, x: m.concatenate((x, x)),
    ):
        assert f(nm, a).tolist() == f(np, b).tolist()


def test_in_place():
    a, b = pair("f8", [3.0, 1.0, 2.0])
    a += 1
    b += 1
    same(a, b)
    a.sort()
    b.sort()
    same(a, b)
    nm.multiply(a, 2, out=a, where=nm.array([True, False, True]))
    np.multiply(b, 2, out=b, where=np.array([True, False, True]))
    same(a, b)
    out, want = nm.zeros(3, SWAPPED + "f4"), np.zeros(3, SWAPPED + "f4")
    nm.add(a, a, out=out)
    np.add(b, b, out=want)
    same(out, want)


def test_creation():
    for f in ("zeros", "ones"):
        same(getattr(nm, f)(3, SWAPPED + "i4"), getattr(np, f)(3, SWAPPED + "i4"))
    same(nm.full(3, 7, SWAPPED + "f4"), np.full(3, 7, SWAPPED + "f4"))
    same(nm.arange(4, dtype=SWAPPED + "i2"), np.arange(4, dtype=SWAPPED + "i2"))
    same(nm.ones_like(pair("f8")[0]), np.ones_like(pair("f8")[1]))


def test_records():
    dtype = [("a", SWAPPED + "i4"), ("b", "f8"), ("c", SWAPPED + "f4", (2,))]
    data = [(1, 2.0, (3, 4)), (5, 6.0, (7, 8))]
    a, b = nm.array(data, dtype=dtype), np.array(data, dtype=dtype)
    assert a.tobytes() == b.tobytes()
    assert repr(a.dtype) == repr(b.dtype)
    assert repr(a) == repr(b)
    assert a.tolist()[0][:2] == b.tolist()[0][:2]
    assert a["a"].dtype.str == SWAPPED + "i4"
    assert (a["a"] + 1).tolist() == (b["a"] + 1).tolist()
    native = a.astype(a.dtype.newbyteorder("="))
    assert native.tobytes() == b.astype(b.dtype.newbyteorder("=")).tobytes()
    same(nm.asarray(b)["a"], b["a"])


@pytest.mark.parametrize("code", ["i4", "f8", "U3", "M8[s]"])
def test_shuffle_works_on_the_array(code):
    """A converted copy must not be what gets shuffled."""
    for d in (code, SWAPPED + code):
        for call in (lambda m, x: m.random.seed(1) or m.random.shuffle(x),
                     lambda m, x: m.random.default_rng(1).shuffle(x)):
            a, b = nm.array(values(code), dtype=d), np.array(values(code), dtype=d)
            call(nm, a)
            call(np, b)
            same(a, b)


def test_byteswap_records():
    dtype = SWAPPED + "i2,(3,)<i4"
    a, b = nm.array([(1, [1, 2, 3])], dtype), np.array([(1, [1, 2, 3])], dtype)
    same(a.byteswap(), b.byteswap())


def test_nat_equals_nat():
    a = nm.array(["2017", "NaT"], dtype=SWAPPED + "M8[Y]")
    nm.testing.assert_array_equal(a, a.astype("M8[Y]"))
    with pytest.raises(AssertionError):
        nm.testing.assert_array_equal(a, nm.array(["2017", "2018"], dtype="M8[Y]"))


def test_clip_out():
    a, b = pair("f8", [-2.0, 0.5, 3.0])
    out, want = nm.zeros(3, SWAPPED + "f8"), np.zeros(3, SWAPPED + "f8")
    a.clip(-0.5, 1.0, out=out)
    b.clip(-0.5, 1.0, out=want)
    same(out, want)


def test_errors_and_promotion():
    a, b = pair("f4")
    for m, x in ((nm, a), (np, b)):
        with pytest.raises(TypeError):
            m.add(x, x, casting="no")
        with pytest.raises(ValueError):
            m.random.default_rng(1).integers(0, 2, size=3, dtype=SWAPPED + "i4")
    assert m.add(x, x, casting="equiv").tolist() == nm.add(a, a, casting="equiv").tolist()
    assert nm.result_type(a.dtype).str == np.result_type(b.dtype).str
    for code in ("f4", "U3"):
        d, e = (m.dtype(code, metadata={"a": 1}).newbyteorder(SWAPPED) for m in (nm, np))
        assert nm.promote_types(d, d).metadata == np.promote_types(e, e).metadata


def test_reductions_into_a_swapped_out():
    for method in ("reduce", "accumulate"):
        shape = () if method == "reduce" else (3,)
        out, want = nm.zeros(shape, SWAPPED + "f8"), np.zeros(shape, SWAPPED + "f8")
        getattr(nm.add, method)(nm.ones(3), out=out)
        getattr(np.add, method)(np.ones(3), out=want)
        same(out, want)
    out, want = nm.zeros(2, SWAPPED + "f8"), np.zeros(2, SWAPPED + "f8")
    nm.add.reduceat(nm.ones(3), [0, 1], out=out)
    np.add.reduceat(np.ones(3), [0, 1], out=want)
    same(out, want)


def test_flags_compare():
    a = nm.arange(6).reshape(2, 3)
    assert a.copy().flags == a.copy().flags
    assert a.flags != a.T.flags
