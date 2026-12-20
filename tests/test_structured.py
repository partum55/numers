"""Records (structured and void dtypes): fields, records, comparisons, sorting, files, ``numers.rec`` and
``numers.lib.recfunctions``, each against NumPy."""

import io

import numers as nr
import pytest
from numers.lib import recfunctions as nrf

np = pytest.importorskip("numpy")
rf = pytest.importorskip("numpy.lib.recfunctions")

PAIR = [("x", "i4"), ("y", "f8")]
DATA = [(3, 1.5), (1, 2.5), (3, -1.0), (2, 0.0)]
NESTED = [("id", "i2"), ("pos", "f4", (2,)), ("inner", [("a", "u1"), ("b", "S3")])]
NESTED_DATA = [(1, (0.5, 1.5), (7, b"ab")), (-2, (2.0, 3.0), (9, b"xyz"))]


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype, (a.dtype, b.dtype)
    assert a.shape == b.shape, (a.shape, b.shape)
    assert repr(a.tolist()) == repr(b.tolist())


def pair(xp, aligned=False):
    return xp.array(DATA, dtype=xp.dtype(PAIR, align=aligned))


@pytest.mark.parametrize("aligned", [False, True])
def test_field_views_share_memory(aligned):
    for xp in (np, nr):
        a = pair(xp, aligned)
        x = a["x"]
        x[1] = 10
        a["y"] = 7
        a["y"][0] += 1 if aligned or xp is np else 0
        if xp is np:
            want = a
        else:
            if not aligned:
                a["y"] = [8, 7, 7, 7]
            same(a, want)
    assert nr.shares_memory(pair(nr)["x"], pair(nr)) is False  # separate arrays
    b = pair(nr, True)
    assert nr.shares_memory(b["y"], b)


def test_unaligned_field_writes_back():
    a, b = pair(nr), pair(np)
    y = a["y"]
    same(y, b["y"])
    y[0] = 1
    y[1:3] = [5, 6]
    a["y"][3] += 2
    b["y"][0], b["y"][1:3] = 1, [5, 6]
    b["y"][3] += 2
    same(a, b)
    n, m = nr.array(NESTED_DATA, NESTED), np.array(NESTED_DATA, NESTED)
    n["pos"][1, 0] = 9
    m["pos"][1, 0] = 9
    same(n, m)


def test_subarray_and_nested_fields():
    a, b = np.array(NESTED_DATA, NESTED), nr.array(NESTED_DATA, NESTED)
    for key in ["id", "pos", "inner"]:
        same(b[key], a[key])
    same(b["inner"]["b"], a["inner"]["b"])
    for v in ([1, 2], 5, np.array([[1, 2], [3, 4]])):
        a["pos"], b["pos"] = v, v
        same(b, a)
    a["inner"]["a"], b["inner"]["a"] = 3, 3
    same(b, a)
    a["inner"], b["inner"] = (4, b"q"), (4, b"q")
    same(b, a)


def test_multi_field_views():
    a, b = pair(np), pair(nr)
    m, n = a[["y", "x"]], b[["y", "x"]]
    assert str(n.dtype) == str(m.dtype)
    same(n, m)
    n[0] = (9.0, 9)
    m[0] = (9.0, 9)
    same(b, a)
    b[["x"]] = nr.zeros(4, [("q", "i4")])
    a[["x"]] = np.zeros(4, [("q", "i4")])
    same(b, a)
    with pytest.raises(KeyError):
        b[["x", "nope"]]
    with pytest.raises(ValueError):
        b["nope"]
    with pytest.raises(ValueError):
        b[["x", "x"]]


def test_whole_records():
    a, b = pair(np), pair(nr)
    a[0], b[0] = (5, 5.5), (5, 5.5)
    a[1:3], b[1:3] = a[2:4].copy(), nr.array(a[2:4])
    same(b, a)
    a[...], b[...] = np.zeros(4, [("p", "i8"), ("q", "f4")]), nr.zeros(4, [("p", "i8"), ("q", "f4")])
    same(b, a)


def test_record_scalars():
    a, b = pair(np), pair(nr)
    s, t = a[0], b[0]
    assert t["x"] == s["x"] and type(t["x"]).__name__ == type(s["x"]).__name__
    assert t[1] == s[1] and t[-1] == s[-1]
    t["x"], s["x"] = 42, 42
    t[1], s[1] = 0.25, 0.25
    same(b, a)
    with pytest.raises(IndexError):
        t[2]
    c = nr.array(NESTED_DATA, NESTED)[1]
    same(c["pos"], np.array(NESTED_DATA, NESTED)[1]["pos"])


@pytest.mark.parametrize("code", [
    "a == a", "a != a[::-1]", "a == a[0]", "a[:, None] == a", "n == n[::-1]", "v == v", "v != v[::-1]",
    "a == a.astype([('x', 'i8'), ('y', 'f4')])",
])
def test_compare(code):
    def run(xp):
        names = {"xp": xp, "a": pair(xp), "n": xp.array(NESTED_DATA * 2, NESTED),
                 "v": xp.array([b"ab", b"a", b"ab"], "V2")}
        return eval(code, names)
    same(run(nr), run(np))


def test_compare_errors():
    for bad in ["a == b", "a == 1"]:
        names = {"a": pair(nr), "b": nr.zeros(4, [("z", "i4")])}
        with pytest.raises(TypeError):
            eval(bad, names)


@pytest.mark.parametrize("code", [
    "xp.sort(a)", "xp.argsort(a, kind='stable')", "xp.sort(a, order='y')", "xp.sort(a, order=['x', 'y'])",
    "xp.argsort(a, order='x', kind='stable')", "xp.sort(n)", "xp.unique(a)", "xp.sort(v)",
    "xp.searchsorted(xp.sort(a), a)", "xp.sort(a, order='y')['x']",
])
def test_sort(code):
    def run(xp):
        names = {"xp": xp, "a": pair(xp), "n": xp.array(NESTED_DATA[::-1] * 2, NESTED),
                 "v": xp.array([b"b", b"a\x01", b"a"], "V2")}
        return eval(code, names)
    same(run(nr), run(np))


def test_sort_in_place_with_order():
    a, b = pair(np), pair(nr)
    a.sort(order="y")
    b.sort(order="y")
    same(b, a)


@pytest.mark.parametrize("code", [
    "a.astype([('p', 'i8'), ('q', 'f4')])", "xp.arange(3).astype(PAIR)", "xp.arange(3).astype('i4,(2,)f8')",
    "xp.zeros(2, [('x', 'f8')]).astype('i4')",
])
def test_casts(code):
    def run(xp):
        return eval(code, {"xp": xp, "a": pair(xp), "PAIR": PAIR})
    same(run(nr), run(np))


def test_cast_errors():
    for to in ["i4", "i4,i4,i4", "V12"]:
        with pytest.raises(TypeError):
            pair(nr).astype(to)


def test_npy_round_trip(tmp_path):
    for dtype, data in [(PAIR, DATA), (NESTED, NESTED_DATA)]:
        for xp in (np, nr):
            f = io.BytesIO()
            xp.save(f, xp.array(data, dtype))
            for yp in (np, nr):
                f.seek(0)
                same(yp.load(f), np.array(data, dtype))


def test_npy_every_dtype():
    from test_c6_dtypes import SAMPLES
    for a in SAMPLES.values():
        for xp in (np, nr):
            f = io.BytesIO()
            xp.save(f, xp.array(a))
            for yp in (np, nr):
                f.seek(0)
                same(yp.load(f), a)


TEXT = "x,y,name\n1,2.5,ab\n3,-1,cd\n"


@pytest.mark.parametrize("code", [
    "xp.genfromtxt(io.StringIO(TEXT), delimiter=',', names=True, dtype=None, encoding='utf-8')",
    "xp.genfromtxt(io.StringIO(TEXT), delimiter=',', names=True)",
    "xp.genfromtxt(io.StringIO(TEXT), delimiter=',', skip_header=1, dtype=[('a', 'i4'), ('b', 'f8'), ('c', 'U2')])",
    "xp.loadtxt(io.StringIO(TEXT), delimiter=',', skiprows=1, dtype=[('a', 'i4'), ('b', 'f8'), ('c', 'U2')])",
    "xp.loadtxt(io.StringIO('1 2 3 4\\n5 6 7 8'), dtype=[('a', 'i4'), ('b', 'f8', (2,)), ('c', 'i2')])",
    "xp.fromregex(io.StringIO('a=1 b=2.5\\na=3 b=4'), r'a=(\\d+) b=([\\d.]+)', [('a', 'i4'), ('b', 'f8')])",
    "xp.fromregex(io.StringIO('a=1 a=22'), r'a=(\\d+)', [('a', 'i8')])",
    "xp.genfromtxt(io.StringIO('1,2\\n3,4'), delimiter=',', dtype=None, names='a,b', usecols=(1,))",
    "xp.genfromtxt(io.StringIO('1 2\\n3 4'), dtype='i4,f4', names=['p', 'q'])",
    "xp.genfromtxt(io.StringIO('# a  b c\\n1 2 x'), dtype=None, names=True, encoding=None)",
    "xp.genfromtxt(io.StringIO('1,,ab\\n3,4,'), delimiter=',', dtype=[('a', 'i4'), ('b', 'f8'), ('c', 'U2')])",
    "xp.genfromtxt(io.StringIO('1,,ab\\n3,4,'), delimiter=',', dtype='i4,f8,U2', filling_values=7)",
    "xp.loadtxt(io.StringIO('1 2\\n3 4'), dtype='i4,f4', unpack=True)",
    "xp.loadtxt(io.StringIO('1 ab'), dtype='i4,S2')",
    "xp.loadtxt(io.StringIO('1 2 3 4'), dtype=[('a', 'i4'), ('b', [('c', 'f4'), ('d', 'i2', (2,))])], ndmin=1)",
])
def test_text_files(code):
    def run(xp):
        return eval(code, {"xp": xp, "io": io, "TEXT": TEXT})
    same(run(nr), run(np))


def test_savetxt():
    out = []
    for xp in (np, nr):
        f = io.StringIO()
        xp.savetxt(f, pair(xp), fmt=["%d", "%.2f"])
        g = io.StringIO()
        xp.savetxt(g, pair(xp))
        out.append((f.getvalue(), g.getvalue()))
    assert out[0] == out[1]


# numers.rec

def test_rec_array_attributes():
    for xp in (np, nr):
        r = xp.rec.array(DATA, dtype=PAIR)
        assert isinstance(r, xp.recarray)
        same(r.x, np.array([3, 1, 3, 2], "i4"))
        r.y = 1
        same(r["y"], np.ones(4))
        rec = r[0]
        assert isinstance(rec, xp.record)
        assert rec.x == 3 and rec["y"] == 1
        rec.x = 5
        assert r.x[0] == 5
        assert isinstance(r[1:], xp.recarray)
        assert isinstance(r.x, xp.ndarray if xp is np else nr.Array)


@pytest.mark.parametrize("code", [
    "xp.rec.fromarrays([[1, 2], [1.5, 2.5]], names='a,b')",
    "xp.rec.fromarrays([xp.array([1, 2]), xp.array(['x', 'y'])], dtype=[('a', 'i8'), ('b', 'U1')])",
    "xp.rec.fromrecords([(1, 'a'), (2, 'b')], names=['n', 's'])",
    "xp.rec.fromrecords([(1, 2.0)], formats='i4,f8', names='p,q')",
    "xp.rec.array([(1, 2.0)], formats=['i2', 'f4'], names='p,q')",
    "xp.rec.fromstring(b'\\x01\\x00\\x02\\x00', dtype=[('a', 'i2')])",
    "xp.rec.format_parser(['i4', 'f8'], 'a,b', None).dtype",
    "xp.rec.format_parser('i4,f8', None, ['t1', 't2']).dtype",
    "xp.rec.find_duplicate(['a', 'b', 'a', 'c', 'b'])",
    "xp.rec.array(xp.zeros(2, [('a', 'i4')]))",
    "xp.rec.fromarrays([[1, 2]], names='a').a",
])
def test_rec_functions(code):
    def run(xp):
        r = eval(code, {"xp": xp})
        return r if isinstance(r, list) else np.asarray(r) if not isinstance(r, (np.dtype, nr.dtype)) else str(r)
    want, got = run(np), run(nr)
    if isinstance(want, (str, list)):
        assert got == want
    else:
        same(got, want)


def test_rec_fromfile(tmp_path):
    p = tmp_path / "r.bin"
    np.array(DATA, PAIR).tofile(p)
    same(nr.rec.fromfile(str(p), dtype=PAIR), np.rec.fromfile(str(p), dtype=PAIR))


def test_rec_repr():
    for data in ([(1, 2.0)], [(1, 2.0), (3, 4.0)]):
        assert repr(nr.rec.array(data, dtype=PAIR)) == repr(np.rec.array(data, dtype=PAIR))
    assert repr(nr.rec.array(DATA, dtype=PAIR)[0]) == repr(np.rec.array(DATA, dtype=PAIR)[0]).replace("np.", "numers.")


# numers.lib.recfunctions



def both(code, **extra):
    def run(xp, f):
        names = {"xp": xp, "rf": f, "PAIR": PAIR, "a": pair(xp), "n": xp.array(NESTED_DATA, NESTED),
                 "b": xp.array([(1, 1.0), (3, 3.0)], [("x", "i4"), ("z", "f4")])} | extra
        return eval(code, names)
    return run(nr, nrf), run(np, rf)


@pytest.mark.parametrize("code", [
    "rf.append_fields(a, 'z', xp.arange(4), usemask=False)",
    "rf.append_fields(a, ['z', 'w'], [xp.arange(4), xp.ones(4)], dtypes=['i2', 'f4'], usemask=False)",
    "rf.drop_fields(a, 'y')", "rf.drop_fields(n, ['a'])", "rf.drop_fields(a, ['x', 'y'])",
    "rf.rename_fields(a, {'x': 'X'})", "rf.rename_fields(n, {'a': 'A'})",
    "rf.merge_arrays((a, b[['z']]), flatten=True, usemask=False)", "rf.merge_arrays((a, n), usemask=False)",
    "rf.merge_arrays((a, b[:1]), fill_value=-2, usemask=False)",
    "rf.merge_arrays((xp.arange(2), xp.ones(2)), usemask=False)",
    "rf.stack_arrays((a, b), usemask=False)", "rf.stack_arrays((a, a), usemask=False)",
    "rf.structured_to_unstructured(a)", "rf.structured_to_unstructured(n[['id', 'pos']])",
    "rf.structured_to_unstructured(a, dtype='f4')",
    "rf.unstructured_to_structured(xp.arange(6.).reshape(3, 2), dtype=xp.dtype(PAIR))",
    "rf.unstructured_to_structured(xp.arange(6).reshape(3, 2), names=['p', 'q'])",
    "rf.repack_fields(a[['y']])", "rf.repack_fields(xp.dtype(PAIR, align=True))",
    "rf.repack_fields(xp.dtype(PAIR, align=True), align=True)",
    "rf.join_by('x', a[:2].copy(), b, usemask=False)",
    "rf.join_by('x', a[:2].copy(), b, jointype='outer', usemask=False)",
    "rf.get_names(n.dtype)", "rf.get_names_flat(n.dtype)", "rf.get_fieldstructure(n.dtype)",
    "rf.require_fields(a, [('y', 'f4'), ('w', 'i4')])",
    "rf.apply_along_fields(xp.mean, b)", "rf.flatten_descr(n.dtype)",
    "rf.rec_append_fields(a, 'z', xp.arange(4))", "rf.rec_drop_fields(a, 'y')",
])
def test_recfunctions(code):
    got, want = both(code)
    if isinstance(want, (tuple, list, dict, str)) and not isinstance(want, np.ndarray):
        assert got == want
    else:
        same(got, want)


def test_find_duplicates():
    want, idx = rf.find_duplicates(np.ma.array(pair(np)), key="x", return_index=True)
    got, jdx = nrf.find_duplicates(pair(nr), key="x", return_index=True)
    same(got, want.data)
    same(jdx, idx)


def test_assign_fields_by_name():
    a = pair(np)
    b = np.zeros(4, [("y", "f4"), ("x", "i8")])
    rf.assign_fields_by_name(b, a)
    c = nr.zeros(4, [("y", "f4"), ("x", "i8")])
    nrf.assign_fields_by_name(c, pair(nr))
    same(c, b)


def test_recarray_more():
    for xp in (np, nr):
        r = xp.rec.array(NESTED_DATA, dtype=NESTED)
        assert isinstance(r.inner, xp.recarray)
        same(r.inner.a, np.array([7, 9], "u1"))
        rec = r[1]
        assert rec.inner.b == b"xyz"
        assert rec.pprint().split("\n")[0] == "   id: -2"
        e = xp.rec.array(None, shape=2, formats="i4,f8", names="a,b")
        assert e.shape == (2,) and e.dtype.names == ("a", "b")
        assert r.field(0).tolist() == [1, -2]
        with pytest.raises(AttributeError):
            r.nope


# Regressions found in review.


def test_partition_records():
    for kw, want in (({}, None), ({"order": "y"}, None)):
        a, b = pair(np), pair(nr)
        same(nr.partition(b, 1, **kw), np.partition(a, 1, **kw))
        same(nr.sort(nr.argpartition(b, 1, **kw)), np.sort(np.argpartition(a, 1, **kw)))
    r = nr.array([(1, 3.0), (1, 2.0), (0, 5.0)], dtype=PAIR)
    same(nr.argpartition(r, 1, order="y"), np.array([1, 0, 2]))


def test_view_as_recarray():
    a = nr.array([(1, 2.0)], dtype=PAIR)
    r = a.view(nr.recarray)
    assert isinstance(r, nr.recarray)
    assert r.y.tolist() == [2.0]
    r.x = 5
    assert a["x"].tolist() == [5]
    assert type(r.view(nr.Array)) is nr.Array


def test_compare_empty_records():
    for xp in (np, nr):
        e = xp.zeros(0, dtype=PAIR)
        got = e == e
        assert got.shape == (0,) and got.dtype == bool
        assert (e != e).shape == (0,)
        assert e["y"].shape == (0,)


def test_sort_records_nat_last():
    d = [("d", "M8[D]"), ("i", "i4")]
    data = [(np.datetime64("NaT", "D"), 1), (np.datetime64("2020-01-01"), 2)]
    assert nr.sort(nr.array(data, dtype=d)).tolist() == np.sort(np.array(data, dtype=d)).tolist()


def test_fromregex_str_pattern_unicode():
    args = (r"(\d+) (\w+)", [("n", "i8"), ("s", "U2")])
    want = np.fromregex(io.StringIO("22 bé\n"), *args)
    same(nr.fromregex(io.StringIO("22 bé\n"), *args), want)


def test_genfromtxt_duplicate_names_and_usecols_names():
    text = "a a a_1 b a\n1 2 3 4 5"
    want = np.genfromtxt(io.StringIO(text), names=True)
    got = nr.genfromtxt(io.StringIO(text), names=True)
    assert got.dtype.names == want.dtype.names
    for cols in (("a", "c"), ("c", 0)):
        want = np.genfromtxt(io.StringIO("a b c\n1 2 3"), names=True, usecols=cols)
        got = nr.genfromtxt(io.StringIO("a b c\n1 2 3"), names=True, usecols=cols)
        same(got, want)


def test_load_big_endian_records(tmp_path):
    d = [("x", ">i4"), ("y", ">c8"), ("z", [("w", ">u2", (2,))]), ("s", "S2")]
    a = np.array([(1, 2 + 3j, ([4, 5],), b"hi")], dtype=d)
    np.save(tmp_path / "be.npy", a)
    got = nr.load(tmp_path / "be.npy")
    for name in ("x", "y", "s"):
        assert got[name].tolist() == a[name].tolist()
    assert got["z"]["w"].tolist() == a["z"]["w"].tolist()


def test_record_scalar_iterates():
    for xp in (np, nr):
        s = xp.array([(1, 2.0)], dtype=PAIR)[0]
        assert list(s) == [1, 2.0]
        assert tuple(s) == (1, 2.0)


def test_array_equal_records():
    for xp in (np, nr):
        a = xp.zeros(2, dtype=PAIR)
        b = xp.zeros(2, dtype=PAIR)
        assert xp.array_equal(a, b)
        b["y"][1] = 1
        assert not xp.array_equal(a, b)
        assert not xp.array_equal(a, b[:1])


def test_structured_to_unstructured_view():
    for xp, f in ((np, rf), (nr, nrf)):
        r = xp.zeros(3, dtype=[("a", "f8"), ("b", "f8", (2,))])
        u = f.structured_to_unstructured(r)
        assert u.shape == (3, 3)
        assert xp.shares_memory(r, u)
        u[1, 2] = 4
        assert r["b"][1].tolist() == [0.0, 4.0]
        assert not xp.shares_memory(r, f.structured_to_unstructured(r, copy=True))


def test_savetxt_string_fields():
    a = [(1, 2.5, "ab", b"x")]
    d = [("i", "i4"), ("f", "f8"), ("s", "U3"), ("b", "S2")]
    want, got = io.StringIO(), io.StringIO()
    np.savetxt(want, np.array(a, dtype=d), fmt="%s")
    nr.savetxt(got, nr.array(a, dtype=d), fmt="%s")
    assert got.getvalue() == want.getvalue()
