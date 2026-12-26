"""Differences from NumPy that its own tests found, checked against NumPy itself."""

import io
import itertools

import numers as nr
import numpy as np
import pytest


def test_an_integer_beside_index_arrays_is_one_of_them():
    a = np.arange(3 * 2 * 5 * 6).reshape(3, 2, 5, 6)
    keys = [slice(None), slice(0, 0), np.array([], dtype=np.intp), np.array([[2], [0], [1]]), 1, None, Ellipsis,
            np.array(True), np.array([0, -1]), np.array([True, False])]

    def pick(x, key, own):
        try:
            return np.asarray(x[tuple(own(k) if isinstance(k, np.ndarray) else k for k in key)])
        except IndexError:
            return None

    for n in (1, 2, 3, 4):
        for key in itertools.product(keys, repeat=n):
            want, got = pick(a, key, np.asarray), pick(nr.asarray(a), key, nr.asarray)
            assert (want is None) == (got is None), key
            if want is not None:
                assert want.shape == got.shape and (want == got).all(), key
    b = nr.asarray(a).copy()
    b[0, :, [0, 1]] = nr.arange(12).reshape(2, 1, 6)
    c = a.copy()
    c[0, :, [0, 1]] = np.arange(12).reshape(2, 1, 6)
    assert (np.asarray(b) == c).all()


def test_complex_log_near_the_unit_circle():
    # From mpmath, as in NumPy's test_log_precision_float64.
    for z, want in [(1 + 1e-12j, 5e-25 + 1e-12j),
                    (0.9999995000000417 + 0.0009999998333333417j, 7.831475869017683e-18 + 0.001j),
                    (0.99995000042 - 0.009999833j, -7.015159763822903e-15 - 0.009999999665816696j)]:
        got = nr.log(nr.complex128(z))
        assert abs(got.real / want.real - 1) < 1e-15 and abs(got.imag / want.imag - 1) < 1e-15


@pytest.mark.parametrize("name", ["arcsinh", "arcsin", "arccosh", "arccos"])
def test_complex_arc_functions_keep_their_digits(name):
    r = np.random.default_rng(5)
    parts = 10.0 ** r.uniform(-18, 3, (2, 4000)) * r.choice([-1.0, 1.0], (2, 4000))
    z = parts[0] + 1j * parts[1]
    got, want = np.asarray(getattr(nr, name)(nr.asarray(z))), getattr(np, name)(z)
    np.testing.assert_allclose(got.real, want.real, rtol=2e-15)
    np.testing.assert_allclose(got.imag, want.imag, rtol=2e-15)
    special = np.array([complex(x, y) for x in (0.0, -0.0, 1, -1, 2, -2, np.inf, -np.inf, np.nan)
                        for y in (0.0, -0.0, 1, -1, np.inf, -np.inf, np.nan)])
    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        got, want = np.asarray(getattr(nr, name)(nr.asarray(special))), getattr(np, name)(special)
    np.testing.assert_allclose(got.real, want.real, rtol=2e-15)
    np.testing.assert_allclose(got.imag, want.imag, rtol=2e-15)


def test_complex_power_of_infinities():
    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        for z in [complex(0, np.inf), complex(1, np.inf), complex(-np.inf, 0)]:
            for n in [2, 3, 4, -1, 33]:
                np.testing.assert_array_equal(np.asarray(nr.power(nr.array([z]), n)), np.power(np.array([z]), n))


def test_einsum_sums_pairwise_and_gives_views():
    value = 1.0 + np.finfo(np.float64).eps * 8196
    assert abs(nr.einsum("i->", nr.broadcast_to(nr.array(value), 1_000_000)) / 1_000_000 - value) < 1e-15
    a = nr.arange(9).reshape(3, 3)
    d = nr.einsum("ii->i", a)
    d[...] = 7
    assert a.tolist() == [[7, 1, 2], [3, 7, 5], [6, 7, 7]]
    assert nr.einsum("ij->ji", a).tolist() == a.T.tolist()


@pytest.mark.parametrize("make", [io.StringIO, lambda t: io.BytesIO(t.encode())])
def test_loadtxt_leaves_the_rest_of_the_file(make):
    f = make("# head\n1,2\n\n3,4 # note\n5,6\n7,8\n")
    assert nr.loadtxt(f, delimiter=",", max_rows=2).tolist() == [[1, 2], [3, 4]]
    assert nr.loadtxt(f, delimiter=",").tolist() == [[5, 6], [7, 8]]


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_complex_arithmetic_reports_as_numpy(dtype):
    info = np.finfo(dtype)
    tiny, big = float(info.tiny), float(info.max)
    for a, b, op in [(tiny, big, "/"), (tiny, tiny, "*"), (big, 2, "*"), (1, 0, "/"), (0, 0, "/"), (0, 1, "*")]:
        said = []
        for lib in (np, nr):
            x, y = (lib.array([v], dtype=dtype) for v in (a, b))
            with lib.errstate(all="raise"):
                try:
                    x / y if op == "/" else x * y
                    said.append(None)
                except FloatingPointError as e:
                    said.append(str(e))
        assert said[0] == said[1], (a, op, b)


@pytest.mark.parametrize("n", [13, 34, 101, 1000])
def test_fft_roots_are_exact(n):
    turns = np.arange(n)[:, None] * np.arange(n) % n / np.longdouble(n)
    angle = -2 * np.longdouble("3.14159265358979323846264338327950288") * turns
    got = np.asarray(nr.fft.fft(nr.eye(n)))
    assert np.abs(got - (np.cos(angle) + 1j * np.sin(angle))).max() < (1.5e-15 if n > 64 else 4e-16)


@pytest.mark.parametrize("n", [7, 11, 17, 31, 61, 77, 34])
def test_fft_of_prime_lengths_is_as_exact_as_numpys(n):
    x = np.random.default_rng(n).random((200, n)) + 1j * np.random.default_rng(n + 1).random((200, n))
    ours = np.abs(np.asarray(nr.fft.ifft(nr.fft.fft(nr.asarray(x)))) - x).max()
    assert ours < 1.5 * np.abs(np.fft.ifft(np.fft.fft(x)) - x).max() + 2e-16
    np.testing.assert_allclose(np.asarray(nr.fft.fft(nr.asarray(x))), np.fft.fft(x), atol=1e-13)


def test_a_scalar_never_equals_a_date():
    assert nr.True_ != nr.datetime64("2000", "Y") and nr.int64(1) != nr.datetime64("2000", "Y")


def test_today_is_the_local_date():
    import datetime
    before = datetime.date.today()
    got = nr.datetime64("today").item()
    assert before <= got <= datetime.date.today()


PACKED = [("x", "i8"), ("y", "f8"), ("w", "i4")]  # 20 bytes: every other `x` lies unaligned
WRITES = {
    "setitem": lambda x: x.__setitem__(slice(None), 5),
    "view": lambda x: x[1:].__setitem__(0, 5),
    "iadd": lambda x: x.__iadd__(5),
    "out": lambda x: nr.add(1, 4, out=x),
    "reduce": lambda x: nr.sum([[1, 2, 3], [1, 2, 3]], axis=0, out=x),
    "dot": lambda x: nr.dot(nr.ones((3, 3), int), nr.ones(3, int), out=x),
    "cumsum": lambda x: nr.cumsum([1, 2, 3], out=x),
    "clip": lambda x: nr.clip([1, 2, 3], 2, 3, out=x),
    "take": lambda x: nr.take([1, 2, 3], [2, 1, 0], out=x),
    "fill": lambda x: x.fill(5),
    "put": lambda x: x.put([0], 5),
    "flat": lambda x: x.flat.__setitem__(1, 5),
    "copyto": lambda x: nr.copyto(x, 5),
    "putmask": lambda x: nr.putmask(x, [1, 0, 1], 5),
    "place": lambda x: nr.place(x, nr.array([True, False, True]), [7]),
    "at": lambda x: nr.add.at(x, [0, 0], 5),
    "sort": lambda x: (x.__setitem__(slice(None), [3, 1, 2]), x.sort()),
}


@pytest.mark.parametrize("write", WRITES)
@pytest.mark.parametrize("zeros", [nr.zeros, nr.ma.zeros])
def test_writes_to_an_unaligned_field_reach_the_records(zeros, write):
    records = zeros(3, PACKED)
    x = records["x"]
    WRITES[write](x)
    assert nr.ma.getdata(x).any()
    assert nr.ma.getdata(records["x"]).tolist() == nr.ma.getdata(x).tolist()


@pytest.mark.parametrize("code", [
    "np.str_('a') + np.array(['x', 'yz'])", "np.array(['x']) + np.str_('a')", "'b' + np.str_('a')", "np.str_('a') + 'b'",
    "b'a' + np.bytes_(b'b')", "np.bytes_(b'a') + np.array([b'x'])", "np.str_('a') * 2",
])
def test_text_scalars_join(code):
    want, got = eval(code, {"np": np}), eval(code, {"np": nr})
    assert type(got).__name__.replace("Array", "ndarray") == type(want).__name__
    assert np.asarray(got).tolist() == np.asarray(want).tolist()


def test_subclass_goes_through_array_wrap_when_records_or_times_compare():
    class M(nr.ndarray):
        calls = 0

        def __array_wrap__(self, a, context=None, return_scalar=False):
            M.calls += 1
            return super().__array_wrap__(a, context, return_scalar)

    for d1, d2 in (([("f", "i")],) * 2, ("M8[s]", "d")):
        M.calls = 0
        a, b = nr.zeros(5, d1), nr.zeros(5, d2).view(M)
        assert type(a == b) is type(b == a) is type(a != b) is M
        assert M.calls == 3


def test_class_of_the_result_follows_the_priority():
    class M(nr.ndarray):
        __array_priority__ = 1.0

    class Low(nr.ndarray):
        __array_priority__ = -5.0

    x = nr.eye(2)
    assert type(nr.resize(x.view(M), 5)) is M
    assert type(nr.linspace(x, x.view(M))) is type(nr.kron(x, x.view(M))) is M
    assert type(nr.linspace(x, x.view(Low))) is type(nr.kron(x.view(Low), x)) is type(x)
    assert type(nr.insert(x, 0, x[0].view(M), 0)) is type(x)


def test_diag_of_a_matrix_is_a_view():
    a = nr.eye(3)
    d = nr.diag(a)
    assert not d.flags.owndata and not d.flags.writeable


def test_isnat_is_a_ufunc():
    assert isinstance(nr.isnat, nr.ufunc) and nr.isnat.types == np.isnat.types
    a = nr.array(["NaT", "2020-01-01"], "M8[D]")
    out = nr.zeros(2, bool)
    assert nr.isnat(a, out=out) is out and out.tolist() == [True, False]
    assert nr.isnat(nr.timedelta64("NaT", "s")) and nr.isnat(a, where=[True, False], out=out).tolist() == [True, False]
    with pytest.raises(TypeError, match="only defined for"):
        nr.isnat(1)


@pytest.mark.parametrize("dtype", ["S0", "U0", "V0"])
@pytest.mark.parametrize("code", [
    "z.copy()", "np.sort(z)", "np.partition(z, 3)", "z[::2].copy()", "z.reshape(2, 5).T.copy('F')", "z.flatten()", "z.repeat(2)",
    "np.tile(z, 3)", "np.roll(z, 2)", "np.insert(z, 0, z[0])", "np.delete(z, 0)", "np.where([True] * 10, z, z)",
    "np.compress([1, 0, 1], z)", "np.diag(z)", "z.flat[:]", "z.byteswap()", "np.random.default_rng(1).permutation(z)",
])
def test_text_without_width_is_copied_safely(dtype, code):
    # Its elements have no bytes; their copies are one character wide.
    def run(xp):
        return eval(code, {"np": xp, "z": xp.zeros(10, [("x", dtype)])["x"]})

    ours, theirs = run(nr), run(np)  # NumPy's elements are what the memory next to them holds
    assert (ours.shape, ours.dtype.kind) == (theirs.shape, theirs.dtype.kind)
    assert set(ours.ravel().tolist()) == {"" if dtype == "U0" else b""}


def test_datetimes_as_text_past_64_bits():
    # The digits are written from the date, not from a count of attoseconds.
    for value, unit in (("2032-07-18T12:23:34.123456", "as"), ("9999-12-31", "ns"), ("2032-07-18", "us")):
        assert nr.datetime_as_string(nr.datetime64(value), unit) == np.datetime_as_string(np.datetime64(value), unit)


def test_einsum_views_have_a_base():
    a = nr.arange(27).reshape(3, 3, 3)
    for expression in ("...", "kji", "...ii->...i", "iii->i"):
        assert nr.einsum(expression, a).base is a.base
    assert nr.einsum(a, [0, 0, 0], [0]).base is a.base


def test_buffer_strides_of_contiguous_arrays():
    a = nr.lib.stride_tricks.as_strided(nr.ones((1, 10, 10)), strides=(-1, 80, 8))
    assert memoryview(a).strides == (800, 80, 8) and memoryview(a.T).strides == (8, 80, 800)


def test_formatters_of_text_and_times():
    text = nr.array(["abc", "def"])
    assert nr.array2string(text, formatter={"numpystr": lambda s: s * 2}) == "[abcabc defdef]"
    times = nr.array(["2001-01-01"], "M8[D]")
    assert nr.array2string(times, formatter={"datetime": lambda t: str(t)[:4]}) == "[2001]"


def test_messages_name_what_is_wrong():
    with pytest.raises(ValueError, match="non-broadcastable output"):
        nr.positive([1, 2], out=nr.empty(1))
    with pytest.raises(ValueError, match="non-broadcastable output"):
        nr.matmul(nr.ones((0, 1, 1)), nr.ones((0, 1, 1)), out=nr.ones((1, 1, 1)))
    with pytest.raises(ValueError, match="Invalid number of FFT data points"):
        nr.fft.fft([])
    with pytest.raises(AssertionError, match=r"DESIRED: matrix\("):
        nr.testing.assert_array_equal(nr.array([1, 2]), nr.asmatrix([1, 2]))
    for parts in ((1j, 1j), (1, None), (None, 1)):
        with pytest.raises(TypeError, match="Could not convert arguments"):
            nr.complex64(*parts)


def test_format_float_takes_any_real_number():
    assert nr.format_float_positional(3) == nr.format_float_positional(nr.array(3.0)) == "3."
    for bad in ("a", nr.array([1.5])):
        with pytest.raises(TypeError):
            nr.format_float_positional(bad)


def test_reductions_of_a_subclass_go_through_its_array_ufunc():
    def calls(xp):
        log = []

        class A(xp.ndarray):
            def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
                log.append((ufunc.__name__, method))
                inputs = [x.view(xp.ndarray) if isinstance(x, A) else x for x in inputs]
                return super().__array_ufunc__(ufunc, method, *inputs, **kwargs)

        a = xp.array([[1, 2, 3], [1, 2, 3]]).view(A)
        results = a.any(), a.all(), a.max(), a.min(axis=0), a.sum(axis=1, keepdims=True), a.prod()
        return log, [r.tolist() for r in results]

    assert calls(nr) == calls(np)


def test_sort_gives_a_subclass_the_arguments_by_name():
    class A(nr.ndarray):
        def sort(self, **kwargs):
            A.given = kwargs

        def argsort(self, **kwargs):
            A.given = kwargs

    for function in (nr.sort, nr.argsort):
        function(nr.arange(3).view(A))
        assert A.given == {"axis": -1, "kind": None, "order": None, "stable": None}
        function(nr.arange(3).view(A), descending=True)
        assert A.given["descending"]


@pytest.mark.parametrize("mark", [{"__array_priority__": 10000}, {"__array_ufunc__": None}])
def test_records_leave_the_comparison_to_who_asks_for_it(mark):
    other = type("Other", (), {"__eq__": lambda s, o: "eq", "__ne__": lambda s, o: "ne", **mark})()
    a = nr.array([(0, 1), (2, 3)], "i4,i4")
    assert (a == other, other == a, a != other) == ("eq", "eq", "ne")


@pytest.mark.parametrize("pair", [(["2001-01-01", "NaT"], ["NaT", "2002-01-01"]), (["2003-01-01", "2001-01-01"], ["2001-01-01"])])
@pytest.mark.parametrize("name", ["union1d", "intersect1d", "setdiff1d", "setxor1d"])
def test_set_operations_of_times(name, pair):
    def run(xp):
        r = getattr(xp, name)(*(xp.array(v, "M8[D]") for v in pair))
        return str(r.dtype), r.astype("i8").tolist()

    assert run(nr) == run(np)


def test_polyval_keeps_the_mask():
    x = nr.ma.array([1, 2, 3], mask=[False, True, False])
    r = nr.polyval([7, 5, 3], x)
    assert r.mask.tolist() == [False, True, False] and r.tolist() == [15, None, 81]


def test_empty_text_equals_an_empty_array():
    nr.testing.assert_array_equal(nr.array([], "U1"), [])
    with pytest.raises(AssertionError, match="Mismatched elements: 1 / 1"):
        nr.testing.assert_array_equal(nr.array(["a"]), [1.0])


def test_an_output_of_a_wrong_shape_is_named():
    for f in (lambda xp: xp.add(xp.ones(2), 1, out=xp.empty(1)), lambda xp: xp.add(1, 2, out=xp.empty((2, 0))[0, :0]),
              lambda xp: xp.add(1, 2, out=xp.empty(3)), lambda xp: xp.sin(xp.ones((2, 3)), out=xp.empty((3, 2)))):
        def run(xp, f=f):
            try:
                return f(xp).shape
            except ValueError as e:
                return str(e).replace(" ", "")

        assert run(nr) == run(np)


def test_err_msg_follows_the_header():
    def run(xp, name, *args):
        with pytest.raises(AssertionError) as e:
            getattr(xp.testing, name)(*args, err_msg="look here")
        return str(e.value).splitlines()[:4]

    for name in ("assert_array_equal", "assert_allclose", "assert_array_less", "assert_array_almost_equal"):
        assert run(nr, name, [3, 1], [1, 2]) == run(np, name, [3, 1], [1, 2])


@pytest.mark.parametrize("copy", [False, True])
def test_unstructured_recarray_is_a_recarray(copy):
    from numers.lib.recfunctions import structured_to_unstructured

    a = nr.array([(1, 2), (3, 4)], [("a", "i4"), ("b", "i4")]).view(nr.rec.recarray)
    r = structured_to_unstructured(a, copy=copy)
    assert type(r) is nr.rec.recarray and r.tolist() == [[1, 2], [3, 4]] and nr.shares_memory(a, r) != copy


def test_array_of_a_memmap(tmp_path):
    m = nr.memmap(tmp_path / "m", mode="w+", dtype="f8", shape=(2, 3))
    m[:] = 1.5
    for a in (nr.array(m, subok=True), nr.asanyarray(m, "f4")):
        assert a.tolist() == m.tolist() and not nr.shares_memory(a, m)
    assert nr.asanyarray(m) is m


def test_the_cast_of_an_output_is_checked_before_its_shape():
    for xp in (nr, np):
        a = xp.array("1")
        with pytest.raises(TypeError):
            xp.logical_and(a, xp.array([1.0, 2.0]), out=a.copy(), casting="equiv")


def test_a_class_of_generic_without_a_dtype():
    class Text(str, nr.generic):
        pass

    with pytest.raises(TypeError):
        b"def" + Text("abc")
    assert "def" + Text("abc") == "defabc"
