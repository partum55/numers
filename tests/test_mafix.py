"""``numers.ma`` against ``numpy.ma``: records, fill values, ``out=``, printing, subclass behaviour, set operations and
masked records, the parts that NumPy's own tests found wrong in 1.1.0."""

import copy
import pickle
import warnings

import numers as nr
import pytest
from numers import ma

np = pytest.importorskip("numpy")
nma = np.ma

PAIR = [("a", "i8"), ("b", "f8"), ("c", "S3")]
ROWS = [(1, 1.5, b"x"), (2, 2.5, b"yy"), (3, 3.5, b"zzz")]
MASK = [(0, 1, 0), (1, 1, 1), (0, 0, 0)]
NESTED = [("p", "i4"), ("q", [("r", "f8"), ("s", "i4", (2,))])]
NESTED_ROWS = [(1, (0.5, (1, 2))), (2, (1.5, (3, 4)))]
NESTED_MASK = [(0, (1, (0, 1))), (1, (0, (1, 1)))]


def plain(x):
    """``x`` as NumPy arrays: ``(type name, data, mask, fill value)`` for masked arrays."""
    if x is ma.masked or x is nma.masked:
        return "masked"
    if isinstance(x, (ma.MaskedArray, nma.MaskedArray)):
        mask = x.mask
        mask = "nomask" if mask is ma.nomask or mask is nma.nomask else repr(np.asarray(mask).tolist())
        return "ma", str(x.dtype), x.shape, repr(np.asarray(x.filled()).tolist()), mask, repr(x.fill_value.item())
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    if isinstance(x, slice):
        return x
    x = np.asarray(x)
    return str(x.dtype), x.shape, repr(x.tolist())


def run(code, **more):
    def of(xp, m):
        names = {"np": xp, "ma": m, "r": m.array(ROWS, mask=MASK, dtype=PAIR),
                 "n": m.array(NESTED_ROWS, mask=NESTED_MASK, dtype=NESTED),
                 "x": m.array([[1.0, -2.0, 3.0], [4.0, 0.0, -6.0]], mask=[[0, 1, 0], [0, 0, 1]]),
                 "i": m.array([5, 3, 9, 3], mask=[0, 0, 1, 0]), **more}
        scope = dict(names)
        *body, last = code.split("; ")
        for line in body:
            exec(line, scope)
        return eval(last, scope)
    return of(nr, ma), of(np, nma)


def same(code):
    ours, theirs = run(code)
    assert plain(ours) == plain(theirs)


@pytest.mark.parametrize("code", [
    "r", "r['a']", "r[['a', 'c']]", "r[1:]", "r[[0, 2]]", "r[0].tolist()", "r[1].tolist()", "r.tolist()", 
    "r[0].filled()", "r.filled()", "r.filled((7, 8, 'q'))", "n.filled(0)", "n['q']", "n['q']['s']", "r.recordmask",
    "n.recordmask", "r == r[::-1]", "r != r[::-1]", "r == r", "r.fill_value", "n.fill_value",
    "r[0] = ma.masked; r", "r['b'] = 7; r", "r['b'][1] = ma.masked; r", "r[1] = (9, 9.5, 'n'); r", "r.mask = True; r",
    "r.mask = [1, 0, 1]; r", "r.mask = ma.nomask; r", "r.fill_value = (-1, -2, 'z'); r['a']",
    "r['a'].set_fill_value(5); r", "ma.concatenate([r, r[:1]])", "r.reshape(3, 1)", "r.copy()", "r.toflex()",
    "ma.fromflex(r.toflex())", "ma.flatten_structured_array(r[['a', 'b']])", "ma.flatten_mask(r.mask)",
    "ma.make_mask_descr(n.dtype)", "ma.make_mask_none(2, n.dtype)", "ma.mask_or(r.mask, r.mask[::-1])",
    "ma.masked_all(2, n.dtype).mask", "r.view([('u', 'i8'), ('v', 'f8'), ('w', 'S3')])",
    "ma.array(ROWS, dtype=PAIR)", "ma.array(ROWS, mask=[0, 1, 0], dtype=PAIR)", "ma.sort(r, order='b')",
    "ma.zeros(2, PAIR)", "r.astype([('a', 'f4'), ('b', 'f4'), ('c', 'S5')])",
])
def test_records(code):
    ours, theirs = run(code, ROWS=ROWS, PAIR=PAIR)
    if isinstance(ours, nr.dtype):
        assert str(ours) == str(theirs)
    else:
        assert plain(ours) == plain(theirs)


@pytest.mark.parametrize("code", [
    "str(r)", "repr(r)", "str(n)", "repr(n)", "str(r[0])", "repr(r[1])", "str(x)", "repr(x)", "str(i)", "repr(i)",
    "repr(ma.arange(2000))", "a = ma.arange(2000); a[1:50] = ma.masked; repr(a)", "repr(x[:1])",
    "a = ma.arange(40); a[3] = ma.masked; repr(a)", "a = ma.ones((120, 3)); a[2, 1] = ma.masked; str(a)",
    "repr(ma.array(['a', 'bc'], mask=[0, 1]))", "str(ma.array('caf\\xe9'))", "str(ma.array('u', mask=True))",
    "repr(ma.array([1, 2], mask=True))", "repr(ma.array([], dtype='i4'))", "repr(ma.array(3, mask=1))",
    "repr(ma.array([1 + 2j, 3], mask=[0, 1]))", "repr(ma.array(['2020-01-01'], dtype='M8[D]', mask=[0]))",
    "format(x)", "str(ma.masked)", "repr(ma.masked)",
])
def test_printing(code):
    ours, theirs = run(code)
    assert ours.replace("numers.", "np.") == theirs


def test_printing_shows_numers_scalars():
    a = ma.array([1, 2], dtype="i1", mask=[0, 1])
    assert repr(a) == repr(nma.array([1, 2], dtype="i1", mask=[0, 1])).replace("np.int64", "numers.int64")


@pytest.mark.parametrize("name", ["sum", "prod", "min", "max", "mean", "var", "std", "ptp", "any", "all", "cumsum",
                                  "cumprod", "round", "argmin", "argmax"])
@pytest.mark.parametrize("masked_out", [True, False])
def test_out(name, masked_out):
    def of(xp, m):
        x = m.array([[1.0, -2.0, 3.0], [4.0, 0.0, -6.0]], mask=[[0, 1, 0], [0, 1, 1]])
        shape = x.shape if name in ("cumsum", "cumprod", "round") else (3,)
        dtype = "i8" if name.startswith("arg") else bool if name in ("any", "all") else float
        out = xp.zeros(shape, dtype)
        out = m.array(out) if masked_out else out
        kw = {} if name == "round" else {"axis": 0}
        r = getattr(x, name)(out=out, **kw)
        assert r is out
        return r
    ours, theirs = of(nr, ma), of(np, nma)
    assert plain(ours)[1:3] == plain(theirs)[1:3]
    np.testing.assert_array_equal(np.asarray(ma.getmaskarray(ours)), nma.getmaskarray(theirs))
    keep = ~nma.getmaskarray(theirs)
    np.testing.assert_allclose(np.asarray(ma.getdata(ours))[keep], nma.getdata(theirs)[keep])


def test_out_that_cannot_say_masked():
    x = ma.array([[1, 2]], mask=[[0, 1]])
    with pytest.raises(ma.MaskError, match="would be lost"):
        x.min(axis=0, out=nr.zeros(2, int))


@pytest.mark.parametrize("code", [
    "ma.array([1.5, 2], fill_value=3).astype('i4')", "ma.array([1.5, 2]).astype('i4')", "x + 1", "x == 1", "x.sum(0)",
    "x.min(0)", "a = ma.array(x, fill_value=5); a.sum(0)", "a = ma.array(x, fill_value=5); a.std(0)",
    "a = ma.array(x, fill_value=5); a[0]", "ma.array(['3', '4'], fill_value='N').astype(int)", "ma.arange(4, fill_value=2)",
    "np.zeros_like(x)", "np.ones_like(x, dtype=int)", "np.isnan(x)", "ma.default_fill_value(np.dtype('i4,U2'))",
    "ma.minimum_fill_value(np.dtype('i1,(2,)f4'))", "int(ma.maximum_fill_value(np.dtype('i2')))",
    "ma.array([1, 2], dtype='u2').fill_value", "ma.common_fill_value(x, x)", "x.filled(np.array([[7.0], [8.0]]))",
])
def test_fill_values(code):
    same(code)


@pytest.mark.parametrize(("value", "dtype"), [("text", int), (1e20, int), (float("nan"), "i4"), (10**30, "i8")])
def test_fill_values_that_do_not_fit(value, dtype):
    for m in (ma, nma):
        with pytest.raises(TypeError):
            m.array([1, 2], dtype=dtype, fill_value=value)


@pytest.mark.parametrize("code", [
    "np.sum(x)", "np.mean(x, axis=1)", "np.max(x, axis=0)", "np.std(x)", "np.sort(i)", "np.clip(x, 0, 2)", "np.argwhere(x)",
    "np.add(i, i)", "np.sqrt(x)", "np.divide(x, 0)", "np.modf(x)[0]", "np.true_divide(ma.array([1]), 5).mask",
    "np.add(i, 1, out=i.copy())", "np.atleast_2d(i)", "np.tile(i, (2, 1))", "np.flip(x, 1)", "np.roll(i, 1)",
    "np.expand_dims(i, 0)", "np.moveaxis(x, 0, 1)", "np.array(x, subok=True)", "np.asanyarray(x)", "np.asarray(x)",
    "np.strings.strip(ma.array(['a', 'b'], mask=[0, 1]))", "np.ravel(x)", "np.where(x > 1, 1, 0)", "np.array(x)",
    "a = np.ones(4, int); a += i; a", "np.arange(4) + i", "np.int64(2) == i", "np.float64(2) * i", "np.arange(4) < i",
])
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_functions_of_numers(code):
    same(code)


@pytest.mark.parametrize("code", [
    "x.flat[1]", "x.flat[0]", "x.flat[1:4]", "x.flat[5] = 12; x", "x.flat = 3; x", "list(i.flat)", "x.take([0, 4])",
    "x.take(ma.array([0, 1], mask=[0, 1]), axis=1)", "i.choose(0, 1, 2, 3, 4, 5, 6, 7, 8, 9)", "x.trace()", "x.dot(x.T)",
    "x.ravel('F')", "x.count(axis=0)", "x.count(axis=(0, 1))", "x.anom(axis=0)", "x.var(axis=0, ddof=1)",
    "x.std(axis=0, ddof=2)", "x.real", "x.put([0, 1], [7, 8]); x", "x[0, ...]", "x[0, 1, ...]", "i * ma.masked",
    "i[0] * ma.masked", "x.shape = (3, 2); x", "x.tobytes()", "ma.array((i, i[::-1]))",
    "ma.array([1, ma.masked, 3])", "i // 0", "i.view('u8')", "divmod(i, 2)", "ma.diff(x, prepend=0)",
    "ma.array([True, False, True], mask=[0, 0, 1]).any()", "ma.power(x, 2)", "ma.masked_values([1, 2.0], 2, shrink=False)",
    "ma.masked_invalid([1.0, 2])", "ma.resize(i, (2, 4))", "ma.where(x > 0, x, ma.masked)", "ma.outer(i, i)", "ma.inner(i, i)",
    "ma.allclose(x, x)", "ma.allequal(x, x)", "ma.allclose([1, np.inf], [1, np.inf])", "ma.allclose([np.inf], [-np.inf])",
    "ma.choose([0, 1], [[1, 2], [3, 4]])", "ma.clip(x, 0, 2)", "ma.round(x)", "x.sum(axis=0, keepdims=True)",
    "ma.array(np.array(['2020-01-01', 'NaT'], 'M8[D]'), mask=[0, 1]).max()", "i[i > 3] = 0; i",
])
@pytest.mark.filterwarnings("ignore")
def test_methods_and_functions(code):
    same(code)


@pytest.mark.parametrize("code", [
    "ma.unique(i, return_index=True, return_inverse=True)", "ma.unique(ma.array([], dtype=int))",
    "ma.intersect1d(i, [3, 7])", "ma.intersect1d(i, i, assume_unique=False)", "ma.setxor1d(i, [3, 7])",
    "ma.setdiff1d(i, [3])", "ma.setdiff1d(np.array(['a', 'b', 'c']), np.array(['a', 'b']))", "ma.union1d(i, [1, 7])",
    "ma.in1d(i, [3])", "ma.in1d(i, [3], invert=True)", "ma.isin(x, [1.0, 4.0])", "ma.ediff1d(i, to_end=[8, 9], to_begin=0)",
    "ma.notmasked_edges(x)", "ma.notmasked_edges(x, axis=1)", "ma.notmasked_edges(x, axis=0)", "ma.notmasked_contiguous(x, axis=1)",
    "ma.notmasked_contiguous(x, axis=0)", "ma.flatnotmasked_contiguous(x)", "ma.flatnotmasked_edges(x)", "ma.clump_masked(i)",
    "ma.clump_unmasked(i)", "ma.clump_unmasked(ma.array([1, 2], mask=True))", "ma.vander(i)", "ma.mr_[i, 0, 1:3]",
    "ma.mr_['1', x, x]", "ma.average(x, axis=(0, 1), returned=True)", "ma.average(x, axis=0, weights=[1, 3], returned=True)",
    "ma.average(i, weights=ma.array([1, 2, 3, 4], mask=[1, 0, 0, 0]), returned=True)",
    "ma.average(np.ones((2, 3, 4)), axis=(0, 2), weights=np.ones((2, 4)))",
    "ma.average(np.arange(24.0).reshape(2, 3, 4), axis=(2, 0), weights=np.arange(8.0).reshape(4, 2))",
    "ma.median(x)", "ma.median(x, axis=0)", "ma.median(x, axis=(0, 1), keepdims=True)", "ma.median(i)",
    "ma.median(ma.array([1.0, np.nan, 3], mask=[0, 0, 1]))", "ma.median(ma.array([np.inf, 1, 2], mask=[0, 1, 1]))",
    "ma.median(ma.array([1 + 1j, 2, 3], mask=[0, 0, 1]))", "ma.median(ma.array([[1, 2], [3, 4]], mask=[[1, 1], [0, 0]]), axis=1)",
    "ma.compress_rows(x)", "ma.compress_nd(ma.array([1, 2], mask=True))", "ma.mask_rows(x)", "ma.apply_over_axes(ma.sum, x, [0, 1])",
    "ma.stack([i, i], axis=1)", "ma.hstack([i, i], dtype='f4')", "ma.atleast_2d(i)", "ma.hsplit(ma.array([[1, 2], [3, 4]]), 2)",
])
def test_extras(code):
    same(code)


def mk(m, pair):
    return m.array(pair[0], mask=pair[1])


def test_polyfit_leaves_out_masked_points():
    x = [0.0, 1, 2, 3, 4]
    y, w = ([1.0, 3, 99, 7, 9], [0, 0, 1, 0, 0]), ([1.0, 2, 1, 1, 5], [0, 0, 0, 1, 0])
    ours = ma.polyfit(x, mk(ma, y), 1, w=mk(ma, w))
    np.testing.assert_allclose(np.asarray(ours), nma.polyfit(x, mk(nma, y), 1, w=mk(nma, w)))


def test_is_an_array():
    x = ma.array([1, 2, 3], mask=[0, 1, 0])
    assert isinstance(x, nr.ndarray) and type(nr.asarray(x)) is nr.Array and nr.asanyarray(x) is x
    assert isinstance(x, ma.masked_array) and x.view(nr.Array).tolist() == [1, 2, 3]
    assert nr.zeros(3).dtype is nr.ones(2).dtype
    match x:
        case [a, b, c]:
            assert (a, c) == (1, 3) and b is ma.masked
        case _:
            pytest.fail("a masked array is not a sequence")


def test_masked_constant():
    with pytest.raises(ma.MaskError):
        ma.masked[()] = 1
    with pytest.raises(AttributeError):
        ma.masked.shape = (1,)
    with pytest.raises(ma.MaskError):
        nr.zeros((), int)[()] = ma.masked
    a = nr.zeros(2)
    with pytest.warns(UserWarning, match="nan"):
        a[0] = ma.masked
    assert nr.isnan(a[0])
    assert copy.copy(ma.masked) is copy.deepcopy(ma.masked) is pickle.loads(pickle.dumps(ma.masked)) is ma.masked


def test_warnings_and_refusals():
    x = ma.array([[1, 2], [3, 4]])
    for f in (ma.minimum.reduce, ma.argsort):
        with pytest.warns(ma.core.MaskedArrayFutureWarning):
            f(x)
    with pytest.warns(DeprecationWarning):
        ma.mask_rows(x, 0)
    with pytest.raises(ValueError, match="stable"):
        x.sort(stable=True)
    with pytest.raises(ma.MaskError, match="3-argument"):
        ma.power(x, 2, 3)
    with pytest.raises(TypeError, match="unexpected keyword"):
        ma.array([1], maks=[1])


def test_saving_does_not_drop_the_mask(tmp_path):
    with pytest.raises(NotImplementedError):
        nr.save(tmp_path / "a.npy", ma.array([1, 2], mask=[0, 1]))


@pytest.mark.parametrize("make", [
    lambda m: m.array([1, 2, 3], mask=[0, 1, 0], fill_value=7), lambda m: m.array(ROWS, mask=MASK, dtype=PAIR),
    lambda m: m.array(ROWS, mask=MASK, dtype=PAIR)[1],
])
def test_pickle_and_copy(make):
    a = make(ma)
    a._optinfo["note"] = [1]
    for b in (pickle.loads(pickle.dumps(a)), copy.deepcopy(a), copy.copy(a)):
        assert plain(b) == plain(a) and type(b) is type(a)
    assert copy.deepcopy(ma.array([1])).mask is ma.nomask


def test_subclass_keeps_its_notes():
    class Noted(ma.MaskedArray):
        def __new__(cls, note=None, **kwargs):
            self = super().__new__(cls, **kwargs)
            self._optinfo["note"] = note
            return self

    a = Noted("here", data=[1, 2, 3])
    for b in (a + 1, nr.subtract(a, a), a[1:], a.copy()):
        assert type(b) is Noted and b._optinfo["note"] == "here"


def test_array_finalize_is_called():
    class Tagged(nr.Array):
        def __array_finalize__(self, obj):
            self.tag = getattr(obj, "tag", "new")

    a = nr.arange(3).view(Tagged)
    a.tag = "old"
    assert a.view(Tagged).tag == "old" and ma.array(a).baseclass is Tagged


def test_other_libraries_take_ufunc_calls():
    class Wrapped:
        def __init__(self, a):
            self.a = a

        def __array__(self, dtype=None, copy=None):
            return nr.asarray(self.a)

        def __array_ufunc__(self, ufunc, method, *args, **kwargs):
            return Wrapped(ufunc(*(a.a if isinstance(a, Wrapped) else a for a in args), **kwargs))

    m = ma.array([1, 2], mask=[0, 1])
    for r in (nr.add(m, Wrapped(m)), nr.sqrt(Wrapped(m)), nr.add(nr.arange(2), Wrapped(m))):
        assert type(r) is Wrapped and r.a.mask.tolist() == [False, True]


def test_mrecords():
    from numers.ma import mrecords
    from numpy.ma import mrecords as theirs
    made = []
    for m, mr in ((ma, mrecords), (nma, theirs)):
        r = mr.fromarrays([m.array([1, 2, 3], mask=[0, 1, 0]), m.array([1.5, 2.5, 3.5])], names="a,b", fill_value=(9, 8))
        out = [r.a, r["b"], r.recordmask, list(map(list, r.tolist())), str(r), repr(r), list(r[0].tolist()), len(r[0])]
        r.b = m.masked
        out += [r.b, r.filled().tolist()]
        r.a = 5
        r = mr.addfield(r, m.array([7, 8, 9], mask=[1, 0, 0]), "c")
        out += [r.c, r.dtype.names, list(map(list, r[1:].tolist())), mr.fromrecords([(1, "x"), (2, "y")], names="i,j", mask=[0, 1]).filled().tolist()]
        made.append([v if isinstance(v, (str, list, int, tuple)) else plain(v) for v in out])
        with pytest.raises(AttributeError):
            r.nothing
    assert made[0] == made[1]


def test_mrecords_from_text(tmp_path):
    from numers.ma import mrecords
    from numpy.ma import mrecords as theirs
    path = tmp_path / "t.txt"
    path.write_text("a,b,c#\n1,2.5,x\n#skipped\n3,4.5,\n")
    ours, want = (m.fromtextfile(str(path), delimiter=",", missingchar="", varnames=list("abc")) for m in (mrecords, theirs))
    assert list(map(list, ours.tolist())) == want.tolist() and ours.dtype.names == want.dtype.names
    path.write_text("a,b#\n1,2.5\n,3.5\n")  # NumPy cannot read a number that is missing
    assert mrecords.fromtextfile(str(path), delimiter=",").tolist() == [(1, 2.5), (None, 3.5)]


def test_records_with_shaped_fields_as_lists():
    n = ma.array(NESTED_ROWS, mask=NESTED_MASK, dtype=NESTED)
    assert n.tolist() == [(1, (None, [1, None])), (None, (1.5, [None, None]))]


# Review findings of the 1.2 track: read-only arrays, clip, ``@=``, ``copy``, ``byteswap``, axes, ``device``, and
# NumPy's own functions given masked arrays.

A = "a = ma.array([[1, 2, 3], [4, 5, 6]], mask=[[0, 1, 0], [0, 0, 1]])"
F = "f = ma.array([[1., np.nan, 3], [np.nan, np.nan, 6]], mask=[[0, 1, 0], [0, 0, 1]])"
G = "g = ma.array([1., 4, 9, 16, 25], mask=[0, 0, 1, 0, 0])"


@pytest.mark.parametrize("write", [
    "x[0] = 99", "x += 1", "x.sort()", "x.put([0], [9])", "x[1:][0] = 9", "x.data[0] = 9", "x.reshape(3, 1)[0] = 9",
    "x.byteswap(True)", "x @= x", "ma.putmask(x, [1, 0, 0], 9)",
])
def test_read_only(write):
    for x in (ma.array([1, 2, 3]), ma.array(nr.arange(1, 4), mask=[0, 1, 0])):
        for off in ("x.setflags(write=False)", "x.flags.writeable = False", "x.flags['W'] = False"):
            y = x.copy()
            scope = {"x": y, "ma": ma}
            exec(off, scope)
            assert not y.flags.writeable and not y.data.flags.writeable
            with pytest.raises(ValueError, match="read-only|WRITEABLE"):
                exec(write, scope)
            assert y.data.tolist() == [1, 2, 3]
            y.flags.writeable = True
            y[0] = 9
            assert y.data.tolist() == [9, 2, 3]


def test_read_only_source():
    source = nr.arange(3)
    source.flags.writeable = False
    x = ma.array(source)
    with pytest.raises(ValueError):
        x.flags.writeable = True


@pytest.mark.parametrize("code", [
    "ma.array(5).clip(0, 1)", "np.clip(ma.masked, 0, 1)", "ma.masked.clip(0, 1)", "ma.array(5, mask=True).clip(0, 1)",
    "np.clip(ma.array([1, 5], dtype='int8'), 0, 2)", "np.clip(ma.array([1, 5], dtype='uint8'), 0, 2)",
    "ma.clip(ma.array([1, 5], dtype='float32'), 0, 2)", "ma.array([1, 5], dtype='int8').clip(max=2)",
    "a = ma.array([[1, 2], [3, 4]]); b = a.copy(); b @= b; b", "b = ma.array([[1, 2], [3, 4]]); c = b; b @= b; c",
    "b = ma.array([[1, 2], [3, 4]]); b @= ma.array([[1, 2], [3, 4]], mask=[[1, 0], [0, 0]]); b",
    "b = ma.array([[1, 2], [3, 4]], mask=[[1, 0], [0, 0]]); b @= np.array([[1, 2], [3, 4]]); b",
    "np.copy(ma.array([1, 2], mask=[0, 1]))", "np.copy(ma.array([1, 2], mask=[0, 1]), subok=True)",
    "ma.array([1, 2], mask=[0, 1], dtype='int16').byteswap()",
    "a = ma.array([1, 2], mask=[0, 1], dtype='int16'); a.byteswap(True); a",
    "ma.apply_over_axes(ma.sum, ma.array([[1., 2, 3], [4, 5, 6]]), [-3])",
    A + "; np.average(a)", A + "; np.average(a, axis=0, returned=True)",
    A + "; np.average(a, axis=1, weights=[1, 2, 3], returned=True)",
    "np.average(ma.array([1., 2, 3], mask=[0, 1, 0]), weights=[1, 1, 1])",
    A + "; np.nanmax(a)", A + "; np.nanmax(a, axis=0)", A + "; np.nanmean(a, axis=0)",
    A + "; ma.unique(a, return_inverse=True)", "ma.isin(ma.array([[1, 2], [3, 1]], mask=[[0, 1], [0, 0]]), [1])",
    F + "; np.nanmax(f)", F + "; np.nansum(f, axis=1)", F + "; np.nanprod(f, axis=1)", F + "; np.nanmean(f)",
    F + "; np.nanvar(f)", F + "; np.nanargmin(f)", F + "; np.nancumsum(f)", F + "; np.nancumprod(f, axis=1)",
    A + "; np.diff(a)", A + "; np.diff(a, axis=0)", A + "; np.diff(a, n=2)",
    "np.diff(ma.array([True, False, True], mask=[0, 0, 1]))",
    A + "; np.split(a, 2)", A + "; np.array_split(a, 2, axis=1)", A + "; np.hsplit(a, 3)", A + "; np.vsplit(a, 2)",
    A + "; np.unique(a)", A + "; np.unique(a, return_index=True, return_inverse=True, return_counts=True)",
    A + "; np.unique_values(a)",
    A + "; np.fix(a * 1.5)", "np.fix(ma.array(-1.5, mask=True))", A + "; np.kron(a, a)",
    "np.kron(ma.array([1, 2], mask=[0, 1]), [1, 2])", "np.kron([1, 2], ma.array([1, 2], mask=[0, 1]))",
    G + "; np.gradient(g)", G + "; np.gradient(g, edge_order=2)", G + "; np.gradient(g, 2.0)",
    G + "; np.gradient(g, [0., 1, 3, 6, 10])", A + "; np.gradient(a * 1.0)",
    A + "; np.diag(a)", A + "; np.diag(a, 1)", "np.diag(ma.array([1, 2], mask=[0, 1]))",
    G + "; np.add.outer(g, [1, 2])", G + "; np.multiply.outer([1, 2], g)", A + "; np.add.outer(a, a)",
    "np.divide.outer(ma.array([1., 4], mask=[0, 1]), [0, 2])", A + "; np.argwhere(a)",
    # The masked logic of the core.
    "ma.where([1, 0, 1], ma.array([1, 2, 3], mask=[1, 0, 0]), 0)", "ma.where([1, 0], ma.masked, [3, 4])",
    "ma.where(ma.array([1, 0], mask=[0, 1]), [1, 2], ma.masked)",
    "ma.choose([0, 1, 1], [ma.array([1, 2, 3], mask=[1, 0, 0]), [4, 5, 6]])",
    "ma.choose(ma.array([0, 1], mask=[0, 1]), [[1, 2], ma.masked])",
    "ma.convolve(ma.array([1, 2, 3], mask=[0, 1, 0]), [1, 1])",
    "ma.convolve(ma.array([1, 2, 3], mask=[0, 1, 0]), [1, 1], propagate_mask=False)",
    "ma.correlate(ma.array([1., 2, 3], mask=[0, 0, 1]), [1., 1], mode='full')",
    G + "; ma.diff(g, prepend=0)", G + "; ma.diff(g, append=ma.array([1.], mask=[1]))",
    "x = ma.array([1, 2, 3], dtype='int8'); ma.putmask(x, [0, 1, 1], ma.array([7, 8, 9], mask=[0, 1, 0])); x",
    "x = ma.array([1, 2, 3], mask=[0, 1, 0], hard_mask=True); ma.putmask(x, [1, 1, 0], 9); x",
    "ma.allclose(ma.array([1., np.inf, 3], mask=[0, 0, 1]), [1., np.inf, 4])",
    "ma.allclose(ma.array([1., 2], mask=[0, 1]), [1., 3], masked_equal=False)", "ma.allclose([1, 2], [1, 3])",
    "t = np.array([1, 2], dtype='m8[ns]'); ma.allclose(t, t, atol=0)",
    "t = np.array([1, 2], dtype='m8[ns]'); ma.allclose(t, t, atol=np.timedelta64(1, 'ns'))",
    "i = ma.array([1, 2, 3], mask=[0, 1, 0]); ma.take(i, [[0, 1], [2, 0]])",
    "ma.arange(4).take(ma.array([3, 9], mask=[0, 1]))", "ma.array([5, 6]).take(7, mode='clip')",
    "np.sqrt(ma.array([4., -1, 9], mask=[0, 0, 1]))", "np.divide(ma.array([1., 2]), [0, 2])",
])
def test_review_findings(code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same(code)


@pytest.mark.parametrize("code", [
    F + "; np.nanmax(f, axis=0)", F + "; np.nanmax(f, axis=1)", F + "; np.nanmin(f, axis=1)",
    F + "; np.nanmean(f, axis=1)", F + "; np.nanstd(f, axis=0)",
])
def test_nan_slices(code):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        ours, theirs = run(code)
    assert {str(w.message) for w in seen if issubclass(w.category, RuntimeWarning)}
    assert plain(ours)[1:4] == plain(theirs)[1:4]
    assert ma.getmaskarray(ours).tolist() == nma.getmaskarray(theirs).tolist()


@pytest.mark.parametrize("code", [
    "ma.apply_along_axis(np.sum, 5, ma.array([[1., 2, 3], [4, 5, 6]]))",
    "ma.apply_over_axes(ma.sum, ma.array([[1., 2, 3], [4, 5, 6]]), [7])",
    "np.asanyarray([1], device='bogus')",
    F + "; np.nanargmax(f, axis=0)",
])
def test_review_errors(code):
    kinds = []
    for xp, m in ((nr, ma), (np, nma)):
        with pytest.raises(ValueError) as e:
            eval(code.split("; ")[-1], _scope(xp, m, code))
        kinds.append(type(e.value).__name__)
    assert kinds[0] == kinds[1]


def _scope(xp, m, code):
    scope = {"np": xp, "ma": m}
    for line in code.split("; ")[:-1]:
        exec(line, scope)
    return scope
