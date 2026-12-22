"""Reading and converting elements in the other byte order, compared with NumPy."""

import io
import subprocess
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


B = SWAPPED


def outcome(a):
    """Byte order, shape and values of an array, or of each of several."""
    if isinstance(a, (list, tuple)):
        return [outcome(x) for x in a]
    return a.dtype.str, a.shape, a.tolist()


def both(f):
    assert f(nm) == f(np)


def test_nested_records_through_buffers():
    dtype = [("p", [("q", B + "i2"), ("r", B + "c8")]), ("v", B + "f4", (3,))]
    a = np.array([((258, 1 + 2j), [1, 2, 3])], dtype=dtype)
    mine = nm.array([((258, 1 + 2j), [1, 2, 3])], dtype=dtype)
    for source in (a, mine):
        got = nm.asarray(memoryview(source))
        assert got.dtype.descr == a.dtype.descr
        assert got.tobytes() == a.tobytes()


def test_masked_arrays_write_to_the_same_memory():
    def write(m):
        a = m.arange(4, dtype=B + "f8")
        x = m.ma.array(a)
        x[0] = 9
        x += 1
        x[1:][0] = 7
        return a.tolist(), x.tolist(), x.dtype.str

    def shared(m):
        a = m.arange(4, dtype=B + "f8")
        x = m.ma.masked_less(a, 2, copy=False)
        x[3] = 9
        a.view(m.ma.MaskedArray)[0] = 5
        m.ma.putmask(x, [False, False, True, False], 6)
        return a.tolist(), x.tolist(), x.data.tolist()

    def filled(m):
        return outcome(m.ma.filled(m.ma.array(m.arange(3, dtype=B + "f8"), mask=[1, 0, 0]), 2))

    for f in (write, shared, filled):
        both(f)


@pytest.mark.parametrize("name", ["sum", "prod", "max", "min", "mean", "std", "var", "any", "all"])
def test_reductions_write_a_swapped_out(name):
    def f(m):
        a = m.arange(6, dtype=B + "f8").reshape(2, 3)
        results = []
        for axis, shape in ((0, 3), (None, ())):
            out = m.zeros(shape, B + "f8")
            assert getattr(a, name)(axis=axis, out=out) is out
            results.append(outcome(out))
            out = m.zeros(shape, B + "f8")
            getattr(m, name)(a.astype("f8"), axis=axis, out=out)
            results.append(outcome(out))
        return results

    both(f)


def test_other_calls_write_a_swapped_out():
    def f(m):
        a = m.arange(6, dtype=B + "f8").reshape(2, 3)
        results = []

        def into(call, *shapes, dtype=B + "f8"):
            outs = [m.zeros(shape, dtype) for shape in shapes]
            call(*outs)
            results.extend(outcome(o) for o in outs)

        into(lambda o: m.cumsum(a, out=o), 6)
        into(lambda o: a.cumprod(axis=1, out=o), (2, 3))
        into(lambda o: m.nancumsum(a, axis=1, out=o), (2, 3))
        into(lambda o: a.argmax(axis=1, out=o), 2, dtype=B + "i8")
        into(lambda o: m.argmin(a, axis=1, out=o), 2, dtype=B + "i8")
        into(lambda o: m.matmul(a, a.T, out=o), (2, 2))
        into(lambda o: m.vecdot(a, a, out=o), 2)
        into(lambda o, p: m.modf(a, o, p), (2, 3), (2, 3))
        into(lambda o, p: m.divmod(a, a + 1, out=(o, p)), (2, 3), (2, 3))
        into(lambda o: m.random.default_rng(0).permuted(a, out=o), (2, 3))
        into(lambda o: m.random.default_rng(0).permuted(a.astype("f8"), axis=1, out=o), (2, 3))
        return results

    both(f)


def test_nditer_allocates_in_native_order_for_several_operands():
    def f(m):
        a = m.array([3], dtype=B + "u4")
        one = m.nditer([a, None], [], [["readonly"], ["writeonly", "allocate"]])
        two = m.nditer([a, a, None], [], [["readonly"], ["readonly"], ["writeonly", "allocate"]])
        return [d.str for d in one.dtypes], [d.str for d in two.dtypes]

    both(f)


def test_printing_a_huge_array_copies_only_what_is_shown():
    code = f"""
import numers as nm
a = nm.broadcast_to(nm.zeros(1, "{B}f8"), 10**12)
print(repr(a)); print(str(a))
print(repr(nm.broadcast_to(nm.array(["x"], "{B}U1"), 3)))
"""
    done = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("array([0., 0., 0., ..., 0., 0., 0.]")


def test_summarized_and_scalar_text():
    for f in (repr, str):
        for shape in ((2000,), (40, 50)):
            assert f(nm.arange(2000.0).astype(B + "f8").reshape(shape)) == f(np.arange(2000.0, dtype=B + "f8").reshape(shape))
        assert f(nm.array(1.5, B + "f8")) == f(np.array(1.5, B + "f8"))


def test_strict_comparison_sees_the_byte_order():
    a, b = pair("f8")
    nm.testing.assert_array_equal(a, a, strict=True)
    nm.testing.assert_array_equal(a, a.astype("f8"))
    nm.testing.assert_allclose(a, a.astype("f8"))
    for m, x in ((nm, a), (np, b)):
        with pytest.raises(AssertionError, match=f"dtypes {B}f8, float64 mismatch"):
            m.testing.assert_array_equal(x, x.astype("f8"), strict=True)


@pytest.mark.parametrize("version", [(1, 0), (2, 0)])
def test_read_array_header(version):
    file = io.BytesIO()
    np.lib.format.write_array(file, np.arange(2, dtype=B + "f8"), version=version)
    name = f"read_array_header_{version[0]}_0"
    for m in (nm, np):
        file.seek(0)
        m.lib.format.read_magic(file)
        shape, fortran, dtype = getattr(m.lib.format, name)(file)
        assert (shape, fortran, dtype.str) == ((2,), False, B + "f8")


def test_functions_that_took_native_order_only():
    for f in (
        lambda m: outcome(m.trim_zeros(m.array([0, 1, 2, 0], dtype=B + "f8"))),
        lambda m: m.common_type(m.array([1, 2], dtype=B + "f8")).__name__,
        lambda m: outcome(m.indices((2, 3), dtype=B + "i4")),
        lambda m: outcome(m.indices((2, 3), dtype=B + "i4", sparse=True)),
        lambda m: outcome(m.fromfunction(lambda i: i, (3,), dtype=B + "f8")),
    ):
        both(f)


KEEPING = {
    "tile": lambda m, a: m.tile(a, 2),
    "roll": lambda m, a: m.roll(a, 1),
    "pad": lambda m, a: m.pad(a, 1),
    "pad_wrap": lambda m, a: m.pad(a, 2, mode="wrap"),
    "diag": lambda m, a: m.diag(a),
    "diagonal_of": lambda m, a: m.diag(a.reshape(2, 3)),
    "diagflat": lambda m, a: m.diagflat(a),
    "meshgrid": lambda m, a: m.meshgrid(a, a),
    "ix_": lambda m, a: m.ix_(a, a),
    "insert": lambda m, a: m.insert(a, 1, 2),
    "delete": lambda m, a: m.delete(a, 1),
    "extract": lambda m, a: m.extract(a > 1, a),
    "setdiff1d": lambda m, a: m.setdiff1d(a, [1]),
    "gradient": lambda m, a: m.gradient(a),
    "nan_to_num": lambda m, a: m.nan_to_num(a),
    "real_if_close": lambda m, a: m.real_if_close(a),
    "take_along_axis": lambda m, a: m.take_along_axis(a, m.array([1, 0]), 0),
    "permutation": lambda m, a: m.random.default_rng(0).permutation(a),
    "permuted": lambda m, a: m.random.default_rng(0).permuted(a),
    "choice": lambda m, a: m.random.default_rng(0).choice(a, 3),
    "choice_of_rows": lambda m, a: m.random.default_rng(0).choice(a.reshape(2, 3), 3),
    "legacy_permutation": lambda m, a: m.random.RandomState(0).permutation(a),
    "legacy_choice": lambda m, a: m.random.RandomState(0).choice(a, 3),
    "filled": lambda m, a: m.ma.filled(m.ma.array(a, mask=a > 4)),
}


@pytest.mark.parametrize("name", KEEPING)
def test_rearrangements_keep_the_byte_order(name):
    for code in ("f8", "i4", "c16"):
        if code == "i4" and name in ("real_if_close", "gradient"):
            continue
        both(lambda m: outcome(KEEPING[name](m, m.arange(6).astype(B + code))))


def test_nan_to_num_in_place():
    def f(m):
        a = m.array([1.0, np.nan], dtype=B + "f8")
        m.nan_to_num(a, copy=False)
        return outcome(a)

    both(f)


def test_triangles_of_a_swapped_array():
    for name in ("tril", "triu"):
        both(lambda m: outcome(getattr(m, name)(m.arange(4).astype(B + "f8").reshape(2, 2))))


def test_nditer_nbo_iterates_in_native_order():
    def f(m):
        a = m.arange(3).astype(B + "f4")
        with m.nditer(a, [], [["readwrite", "updateifcopy", "nbo"]], casting="equiv") as it:
            dtypes = [d.str for d in it.dtypes]
            it.operands[0][:] = 2
        return dtypes, outcome(a)

    both(f)
