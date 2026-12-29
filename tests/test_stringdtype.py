"""``StringDType``: variable-width strings. An element names a string that its array keeps, so
every road that moves elements between arrays is checked here."""

import pickle

import numers as np
import pytest
from numers.dtypes import StringDType

T = StringDType()


def s(*values, dtype=T):
    return np.array(list(values), dtype=dtype)


def check(a, want, dtype=T):
    assert a.dtype == dtype
    assert a.tolist() == want


def test_dtype():
    assert np.dtype("T") == T and isinstance(T, StringDType)
    assert (T.itemsize, T.alignment, T.kind, T.char, T.num, T.name) == (16, 8, "T", "T", 2056, "StringDType128")
    assert repr(T) == str(T) == "StringDType()" and T.type is str and T.hasobject
    assert repr(StringDType(na_object=None, coerce=False)) == "StringDType(na_object=None, coerce=False)"
    assert StringDType(na_object=np.nan) == StringDType(na_object=float("nan"))
    assert StringDType(na_object=None) != T and T.coerce and not hasattr(T, "na_object")
    for d in (T, StringDType(na_object=None, coerce=False), StringDType(na_object="-")):
        assert pickle.loads(pickle.dumps(d)) == d


def test_creation():
    check(np.zeros(2, T), ["", ""])
    check(np.empty(2, T), ["", ""])
    check(np.ones(2, T), ["1", "1"])
    check(np.full(2, "ab", T), ["ab", "ab"])
    check(np.full(2, 7, T), ["7", "7"])
    check(s("a", "b" * 100, 1, 2.5, True, None, b"x"), ["a", "b" * 100, "1", "2.5", "True", "None", "x"])
    check(np.array([["a"], ["b"]], T), [["a"], ["b"]])
    check(np.array("a", T), "a")
    a = s("a", None, dtype=StringDType(na_object=None))
    assert a.tolist() == ["a", None] and a[1] is None and type(a[0]) is str
    with pytest.raises(ValueError, match="coercion is disabled"):
        s(1, dtype=StringDType(coerce=False))
    assert repr(a) == "array(['a', None], dtype=StringDType(na_object=None))"


def test_casts():
    a = s("1", "12")
    assert a.astype("i8").tolist() == [1, 12]
    assert a.astype("f8").tolist() == [1.0, 12.0]
    assert a.astype("U1").tolist() == ["1", "1"]
    assert a.astype("S3").tolist() == [b"1", b"12"]
    assert s("", "False").astype(bool).tolist() == [False, True]
    assert s("2020-01-02", "NaT").astype("M8[D]").astype(T).tolist() == ["2020-01-02", "NaT"]
    check(np.array([1, -2], "i1").astype(T), ["1", "-2"])
    check(np.array(["ab", "c"]).astype(T), ["ab", "c"])
    check(np.array([1, 2], "m8[s]").astype(T), ["1", "2"])
    check(a.astype("U"), ["1", "12"], "U2")
    check(a.astype("S"), [b"1", b"12"], "S2")
    with pytest.raises(ValueError, match="invalid literal"):
        s("x").astype("i8")
    with pytest.raises(TypeError):
        np.array(["a"]).astype(T, casting="no")
    assert np.can_cast("U5", T) and not np.can_cast(T, "U5") and np.can_cast(T, "U5", "same_kind")
    assert np.promote_types(T, "U5") == T
    with pytest.raises(TypeError):
        np.promote_types(T, "i8")


def test_moves_between_tables():
    """Each of these arrays has strings of its own."""
    a, b = s("a", "bb"), s("ccc", "")
    check(np.concatenate([a, b]), ["a", "bb", "ccc", ""])
    check(np.stack([a, b]), [["a", "bb"], ["ccc", ""]])
    check(np.vstack([a, b]), [["a", "bb"], ["ccc", ""]])
    check(np.hstack([a, np.array(["u"])]), ["a", "bb", "u"])
    check(np.array([a, b]), [["a", "bb"], ["ccc", ""]])
    check(np.where(np.array([True, False]), a, b), ["a", ""])
    check(np.where(np.array([True, False]), a, "zz"), ["a", "zz"])
    check(np.choose([1, 0], [a, b]), ["ccc", "bb"])
    check(np.select([np.array([True, False])], [a], b), ["a", ""])
    check(np.append(a, b), ["a", "bb", "ccc", ""])
    check(np.insert(a, 1, b), ["a", "ccc", "", "bb"])
    check(np.delete(a, 0), ["bb"])
    check(np.repeat(a, 2), ["a", "a", "bb", "bb"])
    check(np.tile(a, 2), ["a", "bb", "a", "bb"])
    check(np.roll(a, 1), ["bb", "a"])
    check(a.take([1, 0, 1]), ["bb", "a", "bb"])
    check(a[::-1], ["bb", "a"])
    check(a[[1, 0]], ["bb", "a"])
    check(a[np.array([True, False])], ["a"])
    check(a.copy(), ["a", "bb"])
    check(a.ravel(), ["a", "bb"])
    check(a.reshape(2, 1).T, [["a", "bb"]])
    check(a.flatten(), ["a", "bb"])
    check(np.compress([False, True], a), ["bb"])
    check(np.take_along_axis(a, np.array([1, 0]), 0), ["bb", "a"])
    check(np.broadcast_to(a, (2, 2)).copy(), [["a", "bb"], ["a", "bb"]])
    check(np.resize(a, 3), ["a", "bb", "a"])


@pytest.mark.parametrize("assign", [
    lambda x, y: x.__setitem__(slice(None), y),
    lambda x, y: x.__setitem__([0, 1], y),
    lambda x, y: x.__setitem__(np.array([True, True]), y),
    lambda x, y: np.copyto(x, y),
    lambda x, y: np.put(x, [0, 1], y),
    lambda x, y: np.place(x, [True, True], y),
    lambda x, y: np.putmask(x, [True, True], y),
    lambda x, y: x.flat.__setitem__(slice(None), y),
    lambda x, y: np.put_along_axis(x, np.array([0, 1]), y, 0),
])
def test_assignment_from_another_array(assign):
    x = s("old", "old")
    assign(x, s("new", "er"))  # the source dies at once
    check(x, ["new", "er"])


def test_views_share_and_copies_do_not():
    a = s("a", "b")
    view, copy = a[:1], a.copy()
    view[0] = "z"
    check(a, ["z", "b"])
    check(copy, ["a", "b"])
    a[1] = a[0]
    a.fill("f")
    check(a, ["f", "f"])


def test_sorting():
    a = s("b", "a", "", "a", "é", "z" * 40, "z" * 40 + "a")
    want = sorted(a.tolist())
    check(np.sort(a), want)
    assert np.argsort(a, kind="stable").tolist() == sorted(range(7), key=lambda i: a[i])
    check(np.unique(a), sorted(set(want)))
    assert (a.max(), a.min()) == (want[-1], want[0])
    assert (a.argmax(), a.argmin()) == (4, 2)
    assert np.searchsorted(np.sort(a), "a", "right") == 3
    b = a.copy()
    b.sort()
    check(b, want)
    assert np.lexsort([s("b", "a")]).tolist() == [1, 0]
    check(s("ab", "c").reshape(2, 1).max(axis=1), ["ab", "c"])
    check(np.maximum(s("a", "c"), s("b", "b")), ["b", "c"])


def test_operators():
    a, b = s("a", "b"), s("a", "c")
    assert (a == b).tolist() == [True, False]
    assert (a != b).tolist() == [False, True]
    assert (a < b).tolist() == [False, True]
    assert (a == np.array(["a", "b"])).tolist() == [True, True]
    check(a + b, ["aa", "bc"])
    check(a + "x", ["ax", "bx"])
    check("x" + a, ["xa", "xb"])
    check(a * 2, ["aa", "bb"])
    check(np.array([0, -1]) * a, ["", ""])
    assert a.sum() == "ab"
    check(a.cumsum(), ["a", "ab"])
    assert np.count_nonzero(s("", "a")) == 1
    with pytest.raises(TypeError):
        a + 1


@pytest.mark.parametrize("na", [None, np.nan, "?"])
def test_missing(na):
    d = StringDType(na_object=na)
    a = s("b", na, "a", dtype=d)
    assert a[1] is na or a[1] == na
    check(a[[2, 1]], ["a", na], d)
    check(np.concatenate([a, a[:1]]), ["b", na, "a", "b"], d)
    assert a.astype(T).tolist() == ["b", str(na), "a"]
    assert a.astype("U4").tolist() == ["b", str(na), "a"]
    assert pickle.loads(pickle.dumps(a)).tolist() == a.tolist()
    if na is None:
        assert (a == a).all() and not (a != a).any()
        for refused in (lambda: np.sort(a), lambda: a < a, lambda: a + a, lambda: a.max(), lambda: np.unique(a)):
            with pytest.raises(ValueError):
                refused()
        with pytest.raises(TypeError):
            a * 2
        assert a.astype(bool).tolist() == [True, False, True]
    elif na is np.nan:
        assert (a == a).tolist() == [True, False, True] and (a != a).tolist() == [False, True, False]
        assert np.isnan(a).tolist() == [False, True, False]
        check(np.sort(a), ["a", "b", na], d)
        check(a + a, ["bb", na, "aa"], d)
        check(a * 2, ["bb", na, "aa"], d)
        assert a.max() is na and a.min() == "a" and a.astype(bool).all()
    else:
        check(np.sort(a), ["?", "a", "b"], d)
        check(a + a, ["bb", "??", "aa"], d)


def test_bytes_are_refused():
    a = s("a")
    with pytest.raises((TypeError, ValueError, BufferError)):
        memoryview(a)
    with pytest.raises(TypeError):
        a.view("i8")
    with pytest.raises(TypeError):
        np.zeros(2, "i8").view(T)
    with pytest.raises((TypeError, ValueError)):
        a.tobytes()
    with pytest.raises((TypeError, ValueError)):
        np.frombuffer(bytes(16), T)
    with pytest.raises(TypeError):
        np.dtype([("x", T)])


def test_files_are_refused(tmp_path):
    a = s("a")
    with pytest.raises(ValueError):
        np.save(tmp_path / "a.npy", a)
    with pytest.raises(ValueError):
        np.savez(tmp_path / "a.npz", a=a)
    with pytest.raises((TypeError, ValueError)):
        np.memmap(tmp_path / "m", dtype=T, mode="w+", shape=2)
    with pytest.raises((TypeError, ValueError)):
        a.tofile(tmp_path / "raw")
    (tmp_path / "raw").write_bytes(bytes(32))
    with pytest.raises((TypeError, ValueError)):
        np.fromfile(tmp_path / "raw", dtype=T)


def test_numpy_round_trip():
    numpy = pytest.importorskip("numpy")
    a = s("a", "b" * 50, dtype=StringDType(na_object=None))
    n = numpy.asarray(a)
    assert n.tolist() == a.tolist() and n.dtype == numpy.dtypes.StringDType(na_object=None)
    check(np.array(n), a.tolist(), a.dtype)
    check(np.asarray(numpy.array(["x"], "T")), ["x"])


def test_threads():
    import threading
    a = s(*["x"] * 100)
    errors = []

    def work(i):
        try:
            for k in range(200):
                a[k % 100] = str(i) * (k % 30)
                np.concatenate([a, a]).tolist()
                a.copy()[::3] = a[::3]
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_missing_and_bytes_casts():
    nan = np.dtypes.StringDType(na_object=np.nan)
    made = np.array([1.5, np.nan]).astype(nan)
    assert made[0] == "1.5" and made[1] is np.nan
    assert np.array(["NaT"], "M8[s]").astype(nan)[0] is np.nan
    assert np.array_equal(made, made.copy(), equal_nan=True) and not np.array_equal(made, made.copy())
    assert np.can_cast(np.dtypes.StringDType(na_object=None), nan)
    assert not np.can_cast(nan, np.dtypes.StringDType())
    assert np.array(["é".encode()]).astype("T").tolist() == ["é"]
    with pytest.raises(UnicodeDecodeError, match="invalid start byte"):
        np.array([b"\xff"]).astype("T")


def test_reductions_and_repeats():
    a = s("a", "bb")
    assert np.add.accumulate(a).tolist() == ["a", "abb"]
    out = np.empty((), "T")
    np.add.reduce(a, out=out)
    assert out.item() == "abb"
    with pytest.raises(OverflowError):
        a * np.uint64(2**63)
    assert np.strings.slice(a, 1, None, np.iinfo(np.intp).max).tolist() == ["", "b"]
    assert "ab" * np.int8(2) == "abab" and np.int64(2) * b"ab" == b"abab"


def test_comparisons_counts_and_times():
    none, nan = (np.dtypes.StringDType(na_object=x) for x in (None, np.nan))
    with pytest.raises(TypeError):
        assert np.array(["a"], none) == np.array(["a"], nan)
    withna = np.array(["z", np.nan], nan)
    assert np.minimum(s("x", "y"), withna).tolist() == ["x", "y"]
    assert str(withna[1:].astype("M8[s]")[0]) == "NaT"
    assert np.count_nonzero(np.array([["", "0"], ["1", ""]], "T"), axis=1).tolist() == [1, 1]
    made = np.loadtxt(["a,b"], dtype="T", delimiter=",", converters=bytes.upper, encoding="bytes")
    assert made.tolist() == ["A", "B"]


@pytest.mark.parametrize("na", ["?", "__nan__"])
def test_string_na_object_is_false(na):
    a = s("a", "", na, dtype=StringDType(na_object=na))
    assert a.astype(bool).tolist() == [True, False, False]
    assert a.nonzero()[0].tolist() == [0] and np.count_nonzero(a) == 1


def test_void_and_struct_casts():
    a = s("ab", "é")
    assert a.astype("V3").tolist() == [b"ab\0", "é".encode() + b"\0"]
    check(a.astype("V3").astype(T), ["ab", "é"])
    with pytest.raises(UnicodeDecodeError, match="invalid start byte"):
        np.array([b"\xff"], "V1").astype(T)
    with pytest.raises(TypeError, match="structured or subarray"):
        a.astype("i8,i8")
    with pytest.raises(TypeError, match="structured or subarray"):
        np.zeros(1, "i8,i8").astype(T)
    with pytest.raises(TypeError, match="VoidDType"):
        a.astype("V")
    assert np.can_cast(T, "V8", "same_kind") and not np.can_cast("V8", T)


def test_numbers_do_not_end_in_nul():
    with pytest.raises(ValueError):
        s("1\0").astype("i8")


@pytest.mark.parametrize("kinds", ["UTU", "UUT", "UTT"])
def test_strings_promote_to_variable_width(kinds):
    a, old, new = (np.array(v, k) for v, k in zip((["ab"], "a", "zz"), kinds))
    check(np.strings.replace(a, old, new), ["zzb"])
    if kinds[1] == "T":
        check(np.strings.center(a, 4, np.array("/", "T")), ["/ab/"])


def test_replace_refuses_a_missing_pattern():
    d = StringDType(na_object=np.nan)
    check(np.strings.replace(s("a", np.nan, dtype=d), "a", "b"), ["b", np.nan], d)
    with pytest.raises(ValueError, match="Null values"):
        np.strings.replace(s("a", dtype=d), "a", s(np.nan, dtype=d))
