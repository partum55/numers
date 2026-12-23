"""numers.testing and small utilities (expected values checked against NumPy 2.x)."""

import decimal
import fractions
import gzip
import io
import operator
import pathlib
import pickle
import warnings

import numers as nr
import pytest


def test_testing_assertions():
    with pytest.raises(AssertionError, match="Arrays are not equal") as e:
        nr.testing.assert_array_equal([1, 2], [1, 3])
    assert "Mismatched elements: 1 / 2 (50%)" in str(e.value)
    with pytest.raises(AssertionError, match="Not equal to tolerance rtol=1e-07, atol=0"):
        nr.testing.assert_allclose([1.0], [1.1])
    with pytest.raises(AssertionError, match="Items are not equal to 7 significant digits"):
        nr.testing.assert_approx_equal(1.0, 1.1)
    with pytest.raises(AssertionError, match="strictly ordered"):
        nr.testing.assert_array_less([2], [1])
    with pytest.raises(AssertionError, match="almost equal to 7 decimals"):
        nr.testing.assert_almost_equal([1.0], [1.1])
    nr.testing.assert_allclose([1.0], [1.0 + 1e-9])
    nr.testing.assert_equal([1, (2, 3)], [1, (2, 3)])
    nr.testing.assert_array_max_ulp(nr.array([1.0]), nr.array([1.0]))
    with nr.testing.assert_raises(ZeroDivisionError):
        1 / 0


def test_formatting():
    assert nr.base_repr(255, 16) == "FF" and nr.base_repr(5, 2, padding=3) == "000101"
    assert nr.binary_repr(-3, width=4) == "1101"
    assert nr.format_float_positional(0.1 + 0.2) == "0.30000000000000004"
    assert nr.format_float_positional(1.5, precision=3, unique=False) == "1.500"
    assert nr.format_float_scientific(1234.5, precision=2) == "1.23e+03"


def test_dtype_queries():
    assert nr.isfortran(nr.ones((2, 3)).T) and nr.isscalar(3) and not nr.isscalar([3])
    assert nr.isdtype(nr.float64, "real floating") and nr.isdtype(nr.int8, ("integral", "bool"))
    assert nr.issubdtype(nr.float32, nr.floating) and not nr.issubdtype(nr.int8, nr.inexact)
    assert nr.issubdtype(nr.float32, nr.inexact) and nr.issubdtype("int32", nr.signedinteger)
    assert nr.issubdtype(nr.floating, nr.inexact)
    assert nr.promote_types("int8", "uint8") == nr.dtype("int16")
    assert not nr.can_cast("float64", "float32") and nr.can_cast("float64", "float32", "same_kind")
    assert nr.can_cast(nr.arange(3), "float64")
    assert nr.result_type(nr.arange(3, dtype="int8"), 1.0) == nr.dtype("float64")
    assert nr.result_type(nr.int16(1), nr.float32(1)) == nr.dtype("float32")


def test_callables():
    assert list(nr.ndindex(2, 2)) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert nr.apply_along_axis(lambda r: r.sum(), 1, nr.arange(6).reshape(2, 3)).tolist() == [3, 12]
    assert nr.apply_along_axis(lambda r: r * 2, 0, nr.arange(6).reshape(2, 3)).tolist() == [[0, 2, 4], [6, 8, 10]]
    assert nr.apply_over_axes(nr.sum, nr.arange(24).reshape(2, 3, 4), [0, 2]).tolist() == [[[60], [92], [124]]]
    assert nr.vectorize(lambda a, b: a + b)([1, 2], 3).tolist() == [4, 5]
    assert nr.vectorize(lambda a: a * 1.5)(nr.arange(3).reshape(3, 1)).tolist() == [[0.0], [1.5], [3.0]]
    x, y = nr.vectorize(lambda a: (a, a * 2))([1, 2])
    assert x.tolist() == [1, 2] and y.tolist() == [2, 4]


# The names NumPy has besides its functions on arrays, compared with NumPy.

np = pytest.importorskip("numpy")


def same(got, want):
    got, w = nr.asarray(got), np.asarray(want)
    assert got.shape == w.shape and got.dtype.name == w.dtype.name, (got.dtype, w.dtype)
    np.testing.assert_allclose(np.asarray(got), w, rtol=1e-13 if w.dtype.itemsize > 8 else 1e-6, atol=1e-14)


def error(f):
    try:
        f()
    except Exception as e:
        return type(e).__name__, str(e)
    return None


BITS = ["PCG64DXSM", "Philox", "SFC64"]


def plain(state):
    """A state with lists for arrays."""
    return {k: plain(v) if isinstance(v, dict) else v.tolist() if hasattr(v, "tolist") else v
            for k, v in state.items()}


@pytest.mark.parametrize("name", BITS)
def test_bit_generators_match_numpy(name):
    for seed in (0, 42, 2**70, [1, 2, 3]):
        ours, theirs = getattr(nr.random, name)(seed), getattr(np.random, name)(seed)
        assert plain(ours.state) == plain(theirs.state)
        assert ours.random_raw(9).tolist() == theirs.random_raw(9).tolist()
        assert plain(ours.state) == plain(theirs.state)
    g, w = nr.random.Generator(getattr(nr.random, name)(7)), np.random.Generator(getattr(np.random, name)(7))
    for draw in (lambda g: g.random(3, dtype="float32"), lambda g: g.integers(0, 100, 5, dtype="int8"),
                 lambda g: g.standard_normal(500), lambda g: g.permutation(20), lambda g: g.gamma(2.5, size=9),
                 lambda g: g.spawn(2)[1].random(3), lambda g: g.integers(0, 2**40, 5), lambda g: g.choice(50, 7)):
        assert draw(g).tolist() == draw(w).tolist()
    legacy = nr.random.RandomState(getattr(nr.random, name)(3)), np.random.RandomState(getattr(np.random, name)(3))
    assert legacy[0].normal(size=5).tolist() == legacy[1].normal(size=5).tolist()


@pytest.mark.parametrize("name", BITS)
def test_bit_generator_states(name):
    a, w = getattr(nr.random, name)(5), getattr(np.random, name)(5)
    a.random_raw(3)
    nr.random.Generator(a).random(dtype="float32")
    b = getattr(nr.random, name)(6)
    b.state = a.state
    c = pickle.loads(pickle.dumps(a))
    assert a.random_raw(6).tolist() == b.random_raw(6).tolist() == c.random_raw(6).tolist()
    w.state = getattr(np.random, name)(8).state
    b.state = getattr(np.random, name)(8).state  # NumPy's own state dict
    assert b.random_raw() == w.random_raw()
    with pytest.raises(ValueError, match=f"state must be for a {name} PRNG"):
        b.state = nr.random.PCG64(1).state
    assert hasattr(b, "jumped") == hasattr(w, "jumped") and hasattr(b, "advance") == hasattr(w, "advance")
    if name != "SFC64":
        for n in (1, 5, -1, 2**130 + 3):
            assert b.jumped(n).random_raw() == w.jumped(n).random_raw()
            b.advance(n), w.advance(n)
            assert plain(b.state) == plain(w.state)


def test_philox_key_and_counter():
    for kw in ({"key": 3}, {"key": [1, 2]}, {"key": 2**127, "counter": 2**200 + 1}, {"counter": [1, 2, 3, 4]}):
        seed = {} if "key" in kw else {"seed": 1}
        a, w = nr.random.Philox(**kw, **seed), np.random.Philox(**kw, **seed)
        assert a.random_raw(5).tolist() == w.random_raw(5).tolist()
    for kw in ({"seed": 1, "key": 1}, {"key": -1}, {"key": 2**128}, {"counter": [1, 2]}):
        assert error(lambda: nr.random.Philox(**kw)) == error(lambda: np.random.Philox(**kw))
    assert nr.random.Philox(key=1).seed_seq is None


def test_seeding_errors_match_numpy():
    nested = []
    nested.append(nested)
    for f in (lambda r: r.SeedSequence([[1, 2], [3]]), lambda r: r.SeedSequence(nested),
              lambda r: r.SeedSequence(1).spawn(-1), lambda r: r.PCG64(1).spawn(-1), lambda r: r.default_rng(1).spawn(-1),
              lambda r: setattr(r.Philox(1), "state", r.Philox(1).state | {"buffer_pos": 5})):
        assert error(lambda: f(nr.random)) == error(lambda: f(np.random))
    assert nr.random.SeedSequence(["1", 2]).pool.tolist() == np.random.SeedSequence(["1", 2]).pool.tolist()


def test_random_submodules():
    from numers.random.bit_generator import ISeedSequence, ISpawnableSeedSequence, SeedlessSeedSequence
    from numers.random.mtrand import RandomState
    assert RandomState is nr.random.RandomState
    state = nr.random.get_state()
    nr.random.mtrand.seed(5)
    assert nr.random.rand() == np.random.RandomState(5).rand()  # one global state
    nr.random.set_state(state)
    for interface in (ISeedSequence, ISpawnableSeedSequence):
        with pytest.raises(TypeError):
            interface()
        assert issubclass(nr.random.SeedSequence, interface)
    with pytest.raises(NotImplementedError):
        SeedlessSeedSequence().generate_state(1)
    assert len(SeedlessSeedSequence().spawn(3)) == 3


def test_long_doubles_are_doubles():
    # float128 is a type of its own (tests/test_float128.py), not a name of longdouble.
    assert nr.longdouble is nr.float64 and nr.clongdouble is nr.complex256 is nr.complex128
    for name, want in (("g", "f8"), ("G", "c16"), ("longdouble", "f8"), ("clongdouble", "c16"),
                       ("complex256", "c16"), (np.longdouble, "f8"), (np.clongdouble, "c16")):
        assert nr.dtype(name) == nr.dtype(want)
    assert nr.finfo(nr.longdouble) is nr.finfo("g") is nr.finfo(nr.float64)
    assert nr.zeros(2, "g").dtype == nr.float64
    with pytest.raises(TypeError):
        nr.dtype("c32")  # a file's 32 bytes an element are no two doubles


@pytest.mark.parametrize("name", ["sqrt", "log", "log2", "log10", "arccos", "arcsin", "arctanh"])
def test_emath(name):
    ours, theirs = getattr(nr.emath, name), getattr(np.emath, name)
    values = [[0.25, 0.5], [-0.5, 0.5], [-2.0, 3.0], [np.nan, 0.5], [2], [-3], -4.0, 0.5, [], [True],
              [1 + 2j, -3], [-3 + 0j]]
    for v in values:
        for dtype in (None, "f2", "f4", "i1", "i4", "c8"):
            a = np.array(v)
            if dtype is not None and np.can_cast(a.dtype, dtype, "same_kind") and a.dtype != bool:
                a = a.astype(dtype)
            with np.errstate(all="ignore"), nr.errstate(all="ignore"):
                want = theirs(a)
                same(ours(nr.asarray(a)), want)
    assert getattr(nr.lib.scimath, name) is ours


def test_emath_two_arguments():
    for x, p in (([2, 4], 2), ([2, 4], -2), ([-2, 4], 2), ([-2.0, 4], [2.5, 0.5]), ([2, 4], [-1, 3]), ([2.0], [3])):
        same(nr.emath.power(x, p), np.emath.power(x, p))
        same(nr.emath.logn(3, x), np.emath.logn(3, x))
    same(nr.emath.logn(-2, [4.0, -4.0]), np.emath.logn(-2, [4.0, -4.0]))
    assert type(nr.emath.sqrt(-1)) is nr.complex128 and nr.emath.sqrt(-1) == 1j


def test_dtype_classes():
    for name in np.dtypes.__all__:
        if name in ("ObjectDType", "StringDType", "register_dlpack_dtype"):
            assert not hasattr(nr.dtypes, name)
            continue
        cls = getattr(nr.dtypes, name)
        assert issubclass(cls, nr.dtype)
        for code in ("?", "i1", "u2", "i4", "u8", "f2", "f4", "f8", "c8", "c16", "U3", "S3", "V3", "M8[s]", "m8",
                     "i4,f8"):
            want = np.dtype(code)
            if name not in ("LongLongDType", "ULongLongDType", "LongDoubleDType", "CLongDoubleDType"):
                assert isinstance(nr.dtype(code), cls) == isinstance(want, getattr(np.dtypes, name)), (name, code)
    d = nr.dtypes
    assert d.Float64DType() == nr.dtype("f8") and d.StrDType(5) == nr.dtype("U5") and d.Float32DType.type is nr.float32
    assert nr.zeros(2, d.Int8DType).dtype == "i1" and not isinstance(3.0, d.Float64DType)
    assert isinstance(nr.dtype("g"), d.LongDoubleDType)
    for f in (lambda m: m.Float64DType(1), lambda m: m.VoidDType(3), lambda m: m.StrDType(-1)):
        assert error(lambda: f(nr.dtypes))[0] == error(lambda: f(np.dtypes))[0]


def test_exceptions():
    for name in np.exceptions.__all__:
        ours, theirs = getattr(nr.exceptions, name), getattr(np.exceptions, name)
        assert [c.__name__ for c in ours.__mro__] == [c.__name__ for c in theirs.__mro__]
    for args in ((2, 1), (2, 1, "error"), ("text",)):
        ours, theirs = nr.exceptions.AxisError(*args), np.exceptions.AxisError(*args)
        assert (str(ours), ours.axis, ours.ndim) == (str(theirs), theirs.axis, theirs.ndim)
    with pytest.raises(nr.exceptions.AxisError, match="axis 3 is out of bounds for array of dimension 1"):
        nr.zeros(2).sum(axis=3)


def test_typing():
    import typing

    import numers.typing as npt

    def f(a: npt.ArrayLike, d: npt.DTypeLike) -> npt.NDArray[nr.float64]: ...

    hint = typing.get_type_hints(f)["return"]
    # As in NumPy, these are `type` aliases.
    assert typing.get_origin(hint) is npt.NDArray and typing.get_args(hint) == (nr.float64,)
    array = npt.NDArray.__value__
    assert array.__origin__ is nr.Array and array.__args__[1].__origin__ is nr.dtype
    assert dir(npt) == [n for n in dir(np.typing) if n[0] != "_"] and npt.NDArray[typing.Any].__args__ == (typing.Any,)
    with pytest.warns(DeprecationWarning, match="NBitBase"):
        base = npt.NBitBase
    assert issubclass(npt._8Bit, npt._64Bit) and issubclass(npt._64Bit, base)
    with pytest.raises(TypeError, match="cannot inherit from final class"):
        type("Mine", (base,), {})


def test_strided_views():
    a, w = nr.arange(24).reshape(4, 6), np.arange(24).reshape(4, 6)
    ours, theirs = nr.lib.stride_tricks, np.lib.stride_tricks
    for args in (((3,), (8,)), ((2, 2), (48, 16)), ((3, 4), (0, 8)), (None, None)):
        assert ours.as_strided(a, *args).tolist() == theirs.as_strided(w, *args).tolist()
    v = ours.as_strided(a, (24,), (8,))
    v[5] = -1
    assert a[0, 5] == -1 and not ours.as_strided(a, writeable=False).flags.writeable
    with pytest.raises(ValueError, match="out of bounds"):
        ours.as_strided(a, (25,), (8,))
    a[0, 5] = 5
    for window, axis in ((2, 0), ((2, 3), None), ((1, 2), (1, 1)), (3, -1), ((4, 6), (0, 1)), (0, 0)):
        got, want = (m.sliding_window_view(x, window, axis) for m, x in ((ours, a), (theirs, w)))
        assert got.shape == want.shape and got.tolist() == want.tolist() and not got.flags.writeable
    for bad in ((2, None), (-1, 0), ((1, 2), 0), (9, 0)):
        assert error(lambda: ours.sliding_window_view(a, *bad)) == error(lambda: theirs.sliding_window_view(w, *bad))


def test_array_utils():
    ours, theirs = nr.lib.array_utils, np.lib.array_utils
    a, w = nr.arange(24).reshape(4, 6), np.arange(24).reshape(4, 6)
    for f in (lambda x: x, lambda x: x[::-2, 1:], lambda x: x.T, lambda x: x[1, ::3]):
        got, want = ([b - m.byte_bounds(x)[0] for b in m.byte_bounds(f(x))] for x, m in ((a, ours), (w, theirs)))
        assert got == want
    for args in ((-1, 3), (2, 3), (3, 3), (-4, 3, "axis")):
        assert error(lambda: ours.normalize_axis_index(*args)) == error(lambda: theirs.normalize_axis_index(*args))
    assert ours.normalize_axis_tuple((0, -1), 3) == (0, 2) and ours.normalize_axis_tuple(-1, 3) == (2,)
    assert ours.normalize_axis_tuple([0, -2], 2, allow_duplicate=True) == (0, 0)
    assert ours.normalize_axis_tuple((99, -100), 100) == (99, 0)  # not only axes an array can have
    for args in (((0, 0), 2), ((0, -2), 2, "axes"), ((0, 2), 2, "axes"), (5, 2), (1.5, 2)):
        assert error(lambda: ours.normalize_axis_tuple(*args)) == error(lambda: theirs.normalize_axis_tuple(*args))


def test_operators_mixin():
    class Logged(nr.lib.mixins.NDArrayOperatorsMixin):
        def __init__(self, value):
            self.value = nr.asarray(value)

        def __array_ufunc__(self, ufunc, method, *inputs, out=(), **kwargs):
            inputs = [x.value if isinstance(x, Logged) else x for x in inputs]
            if out:
                kwargs["out"] = tuple(x.value for x in out)
            r = getattr(ufunc, method)(*inputs, **kwargs)
            return tuple(map(Logged, r)) if isinstance(r, tuple) else Logged(r)

    x = Logged([1, 2, 3])
    assert (x - 1).value.tolist() == [0, 1, 2] and (1 - x).value.tolist() == [0, -1, -2]
    assert (nr.arange(3) + x).value.tolist() == [1, 3, 5] and (x == x).value.all() and (-x).value.tolist() == [-1, -2, -3]
    assert (x < 2).value.tolist() == [True, False, False] and nr.add(x, x).value.tolist() == [2, 4, 6]
    assert [p.value.tolist() for p in divmod(x, 2)] == [[0, 1, 1], [1, 0, 1]]
    y = x
    y += 1
    assert y is not None and y.value.tolist() == [2, 3, 4]

    class Refuses(nr.lib.mixins.NDArrayOperatorsMixin):
        def __array_ufunc__(self, *args, **kwargs):
            return NotImplemented

    with pytest.raises(TypeError, match="returned NotImplemented"):
        Refuses() + 1
    assert set(vars(np.lib.mixins.NDArrayOperatorsMixin)) - {"__firstlineno__", "__static_attributes__"} <= set(
        dir(nr.lib.mixins.NDArrayOperatorsMixin))


def test_numpy_version():
    ours, theirs = nr.lib.NumpyVersion, np.lib.NumpyVersion
    versions = ["1.8.0", "1.9.0", "1.9.0a1", "1.9.0b2", "1.9.0rc1", "1.10.0", "1.9.0.dev-abc", "1.9.0a1.dev-abc", "2.0.1"]
    for a in versions:
        assert ours(a).pre_release == theirs(a).pre_release
        for b in versions:
            for op in (operator.lt, operator.le, operator.eq, operator.ne, operator.gt, operator.ge):
                assert op(ours(a), b) == op(theirs(a), b), (a, b, op)
    assert error(lambda: ours("1,9")) == error(lambda: theirs("1,9"))


def test_npy_format():
    ours, theirs = nr.lib.format, np.lib.format
    record = [("a", "i1"), ("b", "<f8", (2,))]
    aligned = {"names": ["a", "b"], "formats": ["i1", "i4"], "offsets": [0, 4], "itemsize": 12}
    for a in (np.arange(6.0).reshape(2, 3), np.asfortranarray(np.ones((2, 3))), np.array(3), np.zeros((0, 2), "i2"),
              np.array(["ab"]), np.zeros(2, record), np.zeros(2, aligned), np.arange(10)[::2],
              np.zeros(2, [("é", "i4")]), np.zeros(2, [("яблуко", "i4")])):
        with warnings.catch_warnings(record=True) as shown:
            warnings.simplefilter("always")
            f, w = io.BytesIO(), io.BytesIO()
            ours.write_array(f, nr.asarray(a))
            theirs.write_array(w, a)
        assert f.getvalue() == w.getvalue()
        assert len({str(x.message) for x in shown}) == len(shown) / 2
        w.write(b"more")
        w.seek(0)
        got = ours.read_array(w)
        assert repr(got.tolist()) == repr(a.tolist()) and got.dtype == a.dtype and w.read() == b"more"
        w.seek(0)
        version = ours.read_magic(w)
        if version < (3, 0):
            assert ours.read_array_header_1_0(w) == (a.shape, a.flags.fnc, nr.dtype(a.dtype))
    f, w = io.BytesIO(), io.BytesIO()
    for m, x, s in ((ours, nr.ones((2, 3)), f), (theirs, np.ones((2, 3)), w)):
        m.write_array_header_2_0(s, m.header_data_from_array_1_0(x))
    assert f.getvalue() == w.getvalue()
    swapped = io.BytesIO()
    theirs.write_array(swapped, np.arange(3, dtype=">i4"))
    swapped.seek(0)
    assert ours.read_array(swapped).tolist() == [0, 1, 2]
    good = w.getvalue() + bytes(48)
    for data in (b"", b"\x93NUMPY", b"notmagic" * 9, good[:40], good[:-1], b"\x93NUMPY\x04\x00" + good[8:]):
        assert error(lambda: ours.read_array(io.BytesIO(data)))[0] == "ValueError"
    with pytest.raises(ValueError, match="Header info length"):
        ours.read_array(io.BytesIO(good), max_header_size=10)
    assert ours.read_array(io.BytesIO(good), max_header_size=10, allow_pickle=True).shape == (2, 3)
    assert ours.magic(1, 0) == theirs.magic(1, 0) and error(lambda: ours.magic(-1, 0)) == error(lambda: theirs.magic(-1, 0))
    for d in ("f8", record, aligned):
        assert ours.dtype_to_descr(nr.dtype(d)) == theirs.dtype_to_descr(np.dtype(d))
        assert ours.descr_to_dtype(theirs.dtype_to_descr(np.dtype(d))) == nr.dtype(d)
    assert ours.descr_to_dtype([("x", ("<f8", (5,)), (2,))]) == nr.dtype([("x", "f8", (2, 5))])
    with pytest.warns(UserWarning, match="Stored array in format 3.0"):
        nr.save(io.BytesIO(), nr.zeros(1, [("яблуко", "i4")]))
    d = nr.dtype("f8", metadata={"a": 1})
    assert ours.drop_metadata(d).metadata is None and ours.drop_metadata(d) == d


def test_arrayterator_and_data_source(tmp_path):
    a, w = nr.arange(3 * 4 * 5).reshape(3, 4, 5), np.arange(3 * 4 * 5).reshape(3, 4, 5)
    for size in (1, 3, 7, 11, 100, None):
        for index in (..., (slice(1, 3), ...), (..., slice(None, None, 2)), (1, slice(2))):
            x, y = nr.lib.Arrayterator(a, size)[index], np.lib.Arrayterator(w, size)[index]
            assert x.shape == y.shape and [int(v) for v in x.flat] == y.__array__().ravel().tolist()
            assert all(b.size <= (size or 60) for b in x)
    (tmp_path / "a.txt").write_text("plain")
    with gzip.open(tmp_path / "b.txt.gz", "wt") as f:
        f.write("packed")
    source = nr.lib.npyio.DataSource(tmp_path)
    assert source.open("a.txt").read() == "plain" and source.open("b.txt", "rt").read() == "packed"
    assert source.exists("a.txt") and not source.exists("c.txt")
    theirs = np.lib.npyio.DataSource(tmp_path)
    for path in ("a.txt", "http://host/x/y.txt", "../../etc/passwd", "/etc/passwd"):
        assert source.abspath(path) == theirs.abspath(path)
    with pytest.raises(FileNotFoundError):
        source.open("c.txt")
    with pytest.raises(ValueError, match="URLs are not writeable"):
        source.open("http://host/x", "w")


def test_ctypeslib():
    import ctypes
    lib = nr.ctypeslib
    a = nr.arange(6, dtype="i4").reshape(2, 3)
    c = lib.as_ctypes(a)
    c[1][2] = 50
    assert a[1, 2] == 50 and type(c)._length_ == 2
    back = lib.as_array(c)
    back[0, 0] = 7
    assert a[0, 0] == 7 and back.dtype == "i4"
    p = ctypes.cast(c, ctypes.POINTER(ctypes.c_int))
    assert lib.as_array(p, (2, 3)).tolist() == a.tolist()
    for f in (lambda: lib.as_array(p), lambda: lib.as_ctypes(a.T), lambda: lib.as_ctypes(nr.broadcast_to(1, (2,)))):
        with pytest.raises(TypeError):
            f()
    for code in ("?", "i1", "u2", "i4", "u8", "f4", "f8"):
        assert lib.as_ctypes_type(code) is np.ctypeslib.as_ctypes_type(code)
    for spec in ([("a", "i2"), ("b", "f8")], {"names": ["a", "b"], "formats": ["i4", "f4"], "offsets": [0, 0]},
                 {"names": ["a", "b"], "formats": ["i1", "i4"], "offsets": [0, 4], "itemsize": 12},
                 [("a", "i2", (2, 3))]):
        ours, theirs = lib.as_ctypes_type(spec), np.ctypeslib.as_ctypes_type(np.dtype(spec))
        assert ctypes.sizeof(ours) == ctypes.sizeof(theirs) and ours.__base__ is theirs.__base__
        assert [n for n, _ in ours._fields_] == [n for n, _ in theirs._fields_]
    with pytest.raises(NotImplementedError):
        lib.as_ctypes_type("c16")
    memcmp = ctypes.CDLL(None).memcmp if hasattr(ctypes.CDLL(None), "memcmp") else None
    pointer = lib.ndpointer("i4", ndim=2, flags="C_CONTIGUOUS")
    if memcmp is not None:
        memcmp.argtypes = [pointer, pointer, ctypes.c_size_t]
        assert memcmp(a, a.copy(), a.nbytes) == 0
        for bad in (a.astype("f8"), a[0], a.T, [1]):
            with pytest.raises(ctypes.ArgumentError):
                memcmp(bad, a, 1)
        memcmp.argtypes = None
        assert memcmp(a.ctypes, a.copy().ctypes, a.nbytes) == 0
    w = np.arange(6, dtype="i4").reshape(2, 3)
    for f in (lambda c: list(c.shape), lambda c: list(c.strides), lambda c: list(c.shape_as(ctypes.c_int)),
              lambda c: c.data_as(ctypes.POINTER(ctypes.c_int))[4]):
        assert f(nr.asarray(w).ctypes) == f(w.ctypes)
    assert a.ctypes.data == a.__array_interface__["data"][0] == a.ctypes._as_parameter_.value
    assert lib.ndpointer("i4", ndim=2, flags="C_CONTIGUOUS") is pointer and lib.ndpointer("i4") is not pointer
    assert lib.ndpointer(shape=2)._shape_ == (2,)
    with pytest.raises(OSError, match="no file with expected extension"):
        lib.load_library("nothing", __file__)


def test_ctypeslib_unions_scalars_and_chars():
    import ctypes as c

    class U(c.Union):
        _fields_ = [("a", c.c_int32), ("b", c.c_float)]

    class S(c.Structure):
        _fields_ = [("u", U), ("s", c.c_char * 3), ("m", c.c_int16 * 2 * 3)]

    class P(c.Structure):
        _pack_, _layout_ = 1, "ms"
        _fields_ = [("a", c.c_int8), ("b", c.c_double)]

    for make in (lambda: (U * 2)(), U, lambda: (S * 2)(), S, lambda: (P * 2)(), P, lambda: c.c_int(3),
                 lambda: c.c_double(1.5), lambda: c.c_bool(True), lambda: c.c_char(b"x"),
                 lambda: (c.c_char * 3)(b"a", b"b")):
        obj = make()
        got, want = nr.ctypeslib.as_array(obj), np.ctypeslib.as_array(obj)
        assert got.shape == want.shape and got.tobytes() == want.tobytes()
        assert got.dtype.names == want.dtype.names and got.dtype.itemsize == want.dtype.itemsize
        if got.dtype.names is None:
            assert got.dtype.str == want.dtype.str
        else:
            assert [got.dtype.fields[n][1] for n in got.dtype.names] == \
                   [want.dtype.fields[n][1] for n in want.dtype.names]
    x = c.c_int(3)
    nr.ctypeslib.as_array(x)[()] = 5
    assert x.value == 5
    p = c.cast((c.c_int * 1)(3), c.POINTER(c.c_int))
    assert nr.ctypeslib.as_array(p, ()).item() == 3
    assert nr.ctypeslib.ndpointer("i4", shape=()).from_address(c.addressof(c.c_void_p(c.addressof(x)))).contents == 5
    # Overlapping fields there and back.
    d = nr.dtype({"names": ["a", "b"], "formats": ["i4", "f4"], "offsets": [0, 0]})
    assert nr.ctypeslib.as_array((nr.ctypeslib.as_ctypes_type(d) * 2)()).dtype == d

    class Bits(c.Structure):
        _fields_ = [("a", c.c_int, 3)]

    with pytest.raises(TypeError, match="bitfields"):
        nr.asarray(Bits())


def test_operators_mixin_in_place_and_out():
    class M(nr.lib.mixins.NDArrayOperatorsMixin):
        def __init__(self, value):
            self.v = value

        def __array_ufunc__(self, ufunc, method, *inputs, out=()):
            inputs = [x.v if isinstance(x, M) else x for x in inputs]
            if out:
                return ufunc(*inputs, out=tuple(x.v if isinstance(x, M) else x for x in out))
            return M(ufunc(*inputs))

    for op in (operator.iadd, operator.isub, operator.imul, operator.ipow, operator.ior):
        a = nr.arange(3)
        assert op(a, M(nr.arange(3))) is a and a.tolist() == op(np.arange(3), np.arange(3)).tolist()
    a = nr.eye(2)
    a @= M(nr.full((2, 2), 3.0))
    assert a.tolist() == [[3.0, 3.0], [3.0, 3.0]]
    out = nr.zeros((), dtype=int)
    nr.add(1, 2, out=(M(out),))
    assert out == 3
    nr.add(2, 2, out=M(out))
    assert out == 4


def test_compare_needs_nans_and_infinities_in_the_same_places():
    for comparison, x, y in ((operator.le, [-np.inf], [np.inf]), (operator.ne, [np.nan], [1.0]),
                             (operator.ne, 1, [np.nan]), (operator.eq, [1.0], [1.0, 2.0])):
        for m in (nr, np):
            with pytest.raises(AssertionError, match="mismatch"):  # NumPy's versions word infinities differently
                m.testing.assert_array_compare(comparison, m.asarray(x), m.asarray(y))
    nr.testing.assert_array_compare(operator.lt, nr.asarray([np.nan, -np.inf]), nr.asarray([np.nan, -np.inf]))
    for x, y, nulp in (([1.0], [1.0 + 3 * 2**-52], 1), ([1j], [2j], 2)):
        errors = []
        for m in (nr, np):
            with pytest.raises(AssertionError) as e:
                m.testing.assert_array_almost_equal_nulp(m.asarray(x), m.asarray(y), nulp)
            errors.append(str(e.value).strip())
        assert errors[0] == errors[1]


@pytest.mark.filterwarnings("ignore:NumPy warning suppression:DeprecationWarning")
def test_testing_helpers(tmp_path):
    t = nr.testing
    lacks = {n for n in np.testing.__all__ if not hasattr(t, n)}
    assert lacks == {"overrides"}

    def warns(kind=UserWarning):
        warnings.warn("careful", kind, stacklevel=1)
        return 3

    assert t.assert_warns(UserWarning, warns) == 3 and t.assert_no_warnings(lambda: 4) == 4
    with pytest.raises(AssertionError, match="Got warnings when calling warns"):
        t.assert_no_warnings(warns)
    with pytest.raises(AssertionError, match="No warning raised"), t.assert_warns(UserWarning):
        pass
    with warnings.catch_warnings(record=True), t.suppress_warnings() as sup:
        log = sup.record(UserWarning, "care")
        sup.filter(RuntimeWarning)
        warns(), warns(RuntimeWarning)
        assert len(log) == len(sup.log) == 1
    with t.clear_and_catch_warnings(modules=[t], record=True) as shown:
        warnings.simplefilter("always")
        warns()
    assert len(shown) == 1

    t.assert_string_equal("a\nb", "a\nb")
    for f in (lambda m: m.assert_string_equal("a\nb", "a\nc"), lambda m: m.assert_string_equal(1, "a"),
              lambda m: m.print_assert_equal("Test", [0, 1], [0, 2])):
        assert error(lambda: f(t)) == error(lambda: f(np.testing))

    def cycle():
        x = []
        x.append(x)

    t.assert_no_gc_cycles(lambda: None)
    with pytest.raises(AssertionError, match="Reference cycles were found when calling cycle: 1 objects"):
        t.assert_no_gc_cycles(cycle)
    t.break_cycles()
    with t.tempdir() as d, t.temppath(suffix=".x", dir=d) as path:
        assert path.endswith(".x") and pathlib.Path(path).exists()
    assert not pathlib.Path(d).exists()
    assert t.measure("sum(range(10))", times=2) >= 0 and t.jiffies() >= 0
    names = {}
    t.runstring("a = 1", names)
    assert names["a"] == 1
    script = tmp_path / "docs.py"
    script.write_text('def f():\n    """\n    >>> f()\n    1\n    """\n    return 1\n')
    t.rundocs(script)
    script = tmp_path / "wrong.py"
    script.write_text('def f():\n    """\n    >>> f()\n    2\n    """\n    return 1\n')
    with pytest.raises(AssertionError, match="Some doctests failed"):
        t.rundocs(script)
    seen = []
    t.run_threaded(seen.append, max_workers=4, pass_count=True)
    assert sorted(seen) == [0, 1, 2, 3]

    class Suite:
        def test_a(self): return 1
        def other(self): return 1

    t.decorate_methods(Suite, lambda f: lambda self: f(self) + 1)
    assert Suite().test_a() == 2 and Suite().other() == 1


def test_assert_equal_as_numpy():
    record = np.array([(1, 2.0), (3, 4.0)], dtype="i4,f8")
    pairs = [(np.nan, np.nan), (np.nan, 1), (np.nan, [np.nan]), (0.0, -0.0), (0.0, 0.0), (1 + np.nan * 1j, 1 + 2j),
             ([1, (2, 3)], [1, (2, 3)]), ([1], [1, 2]), ({"a": 1}, {"a": 2}), ({"a": 1}, {"b": 1}), ("a", "b"), (None, 0),
             (record, record), (record, record[::-1]), (record[:1], record), (np.arange(3), [0, 1, 2]), (np.arange(3), 1),
             (np.array(["a"]), np.array(["b"])), (np.array([np.nan, 1]), np.array([np.nan, 1]))]
    ours = lambda x: nr.asarray(x) if isinstance(x, np.ndarray) else x
    for x, y in pairs:
        fails = error(lambda: np.testing.assert_equal(x, y)) is not None
        assert (error(lambda: nr.testing.assert_equal(ours(x), ours(y))) is not None) == fails, (x, y)
    nan, inf = np.nan, np.inf
    for x, y in ((complex(1, nan), complex(1, 2)), (complex(nan, 1), complex(1, nan)), (complex(nan, inf), complex(nan, 2)),
                 (complex(1, nan), complex(1, nan)), (complex(1, 2), complex(1, 2 + 1e-9)), (1.0, 1 + 0j), (2 + 1j, 2)):
        fails = error(lambda: np.testing.assert_almost_equal(x, y)) is not None
        assert (error(lambda: nr.testing.assert_almost_equal(x, y)) is not None) == fails, (x, y)
    other_nan = nr.array([0x7FF8000000000001], dtype="u8").view("f8")
    nr.testing.assert_array_max_ulp(nr.array([nr.nan]), other_nan, 0)


def test_flags_match_numpy():
    w = np.arange(6).reshape(2, 3)
    read_only = w.copy()
    read_only.flags.writeable = False
    names = [n for n in dir(w.flags) if not n.startswith("_")]
    for f in (lambda x: x.copy(), lambda x: x.copy().T, lambda x: x.copy()[:, ::2], lambda x: x.copy()[0]):
        for base in (w, read_only):
            mine = nr.asarray(base.copy())
            theirs = f(base.copy())
            mine.flags.writeable = theirs.flags.writeable = base.flags.writeable
            mine = f(mine)
            mine.flags.writeable = theirs.flags.writeable = base.flags.writeable
            a, b = mine.flags, theirs.flags
            got = {n: getattr(a, n) for n in names if n != "owndata"}
            assert got == {n: getattr(b, n) for n in names if n != "owndata"}


def test_info():
    out = io.StringIO()
    nr.info(nr.zeros((2, 3)), output=out)
    want = io.StringIO()
    np.info(np.zeros((2, 3)), output=want)

    def lines(s):
        return [line for line in s.getvalue().splitlines() if not line.startswith(("class", "data"))]

    assert lines(out) == lines(want)
    for obj, text in (("matmul", "*** Found in numers ***"), ("nothing_like_it", "Help for nothing_like_it not found."),
                      (nr.linspace, "linspace(start, stop"), (nr.Array, "reshape  --"), (None, "Prints the documentation")):
        out = io.StringIO()
        nr.info(obj, output=out)
        assert text in out.getvalue()


def test_info_of_scalar_types():
    for name in ("generic", "number", "bool_", "int8", "float64", "complex64", "str_", "bytes_", "void", "datetime64",
                 "timedelta64"):
        for obj in (getattr(nr, name), name):
            out = io.StringIO()
            nr.info(obj, output=out)
            assert "Methods:" in out.getvalue(), name
    assert np.dtype(nr.str_) == np.dtype(np.str_) and np.dtype(nr.float32) == np.float32


def test_names_left_out_by_design():
    for name in ("object_", "f2py", "core", "get_include", "test"):
        with pytest.raises(AttributeError, match=f"numers.{name} is not in numers by design: "):
            getattr(nr, name)
    with pytest.raises(AttributeError, match="numers has no C API"):
        nr.get_include
    assert type(nr.zeros(2).flat) is nr.flatiter


def test_assert_equal_of_classes_and_of_scalars_of_other_libraries():
    nr.testing.assert_equal(nr.ndarray, nr.Array)
    with pytest.raises(AssertionError):
        nr.testing.assert_equal(nr.Array, nr.float64)
    for actual, desired in ((np.int32(7), nr.int32(7)), (np.int64(1), 1), (np.float16(1.5), 1.5)):
        nr.testing.assert_equal(actual, desired)
    for x in (np.int32(7), np.float16(1), fractions.Fraction(1, 2), decimal.Decimal(1), [1], nr.arange(1)):
        assert nr.isscalar(x) == np.isscalar(x if not isinstance(x, nr.Array) else np.arange(1)), x
