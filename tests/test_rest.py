"""Behaviour that NumPy's own tests found missing: each case is compared with NumPy."""

import ctypes
import inspect
import operator
import typing

import numers as nu
import numpy as np
import pytest


def both(func):
    return func(np), func(nu)


def same(func):
    want, got = both(func)
    assert type(got).__name__ in (type(want).__name__, "Array")
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert np.asarray(got).dtype == np.asarray(want).dtype


def raises_both(func, error):
    for m in (np, nu):
        with pytest.raises(error):
            func(m)


@pytest.mark.parametrize("a, b", [("U100", "U100"), ("S3", "U1"), ("i4", "i4"), ("U5", "S3")])
def test_promote_types_returns_the_argument(a, b):
    for m in (np, nu):
        x, y = m.dtype(a), m.dtype(b)
        out = m.promote_types(x, y)
        assert (out is x) == (out == x)


@pytest.mark.parametrize("spec", [("i4", (2, 3)), ("f8", 4), ("S3", (2,))])
def test_subarray_dtype(spec):
    want, got = both(lambda m: m.dtype(spec))
    assert (got.shape, got.itemsize, got.name, str(got), repr(got)) == (
        want.shape, want.itemsize, want.name, str(want), repr(want))
    assert got.base == nu.dtype(want.base.str) and got.subdtype[1] == want.subdtype[1]
    assert got == nu.dtype(spec) and hash(got) == hash(nu.dtype(spec))
    assert (got.kind, got.char, got.num, got.type.__name__) == (want.kind, want.char, want.num, want.type.__name__)


def test_dtype_times_a_length():
    for m in (np, nu):
        assert m.dtype("i4") * 3 == m.dtype(("i4", 3)) and 3 * m.dtype("S") == m.dtype("S3")


def test_subarray_dtype_pickles():
    import pickle

    d = nu.dtype(("i4", (2, 3)))
    assert pickle.loads(pickle.dumps(d)) == d


@pytest.mark.parametrize("make", ["zeros", "ones", "empty"])
def test_arrays_of_a_subarray_dtype_take_its_axes(make):
    want, got = both(lambda m: getattr(m, make)((2,), ("i2", (3,))))
    assert (got.shape, got.dtype.str) == (want.shape, want.dtype.str)


def test_full_of_a_subarray_dtype():
    same(lambda m: m.full(2, 7, ("i2", (3,))))


@pytest.mark.parametrize("spec", [b"i4", b"float64", b"S5", b"M8[s]"])
def test_dtype_from_bytes(spec):
    assert nu.dtype(spec).str == np.dtype(spec).str


class Packed(ctypes.Structure):
    _pack_ = 1
    _layout_ = "ms"
    _fields_ = [("a", ctypes.c_uint8), ("b", ctypes.c_uint32)]


class Padded(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint8), ("b", ctypes.c_int16 * 3), ("c", ctypes.c_double)]


class Union(ctypes.Union):
    _fields_ = [("a", ctypes.c_uint8), ("b", ctypes.c_uint32)]


@pytest.mark.parametrize("ctype", [ctypes.c_int, ctypes.c_uint64, ctypes.c_float, ctypes.c_bool,
                                   ctypes.c_char, ctypes.c_size_t, ctypes.c_void_p, Packed, Padded, Union])
def test_dtype_from_ctypes(ctype):
    want, got = np.dtype(ctype), nu.dtype(ctype)
    assert got.itemsize == want.itemsize
    assert got.descr == want.descr if want.names != ("a", "b") or ctype is not Union else got.names == want.names


@pytest.mark.parametrize("name", ["add", "floor_divide", "bitwise_and"])
def test_long_long_loops_are_listed(name):
    want, got = getattr(np, name).types, getattr(nu, name).types
    assert [t for t in got if t[0] in "lLqQ"] == [t for t in want if t[0] in "lLqQ"]
    assert getattr(nu, name).ntypes == len(got)


@pytest.mark.parametrize("kwargs", [{"dtype": "i4"}, {"signature": "ii->i"}, {"sig": ("i4",) * 3}])
def test_dtype_casts_a_python_float(kwargs):
    same(lambda m: m.add(m.arange(3.0), 0.5, casting="unsafe", **kwargs))
    raises_both(lambda m: m.add(m.arange(3), 0.5, dtype="i4"), TypeError)


@pytest.mark.parametrize("dtype", ["S2", "U3", "M8[s]", "i4,f8"])
def test_shuffle_of_any_dtype(dtype):
    def run(m):
        a = m.zeros((8, 2), dtype)
        ints = m.arange(16).reshape(8, 2)
        if dtype == "i4,f8":
            a["f0"] = ints
        else:
            a[...] = ints.astype(dtype)
        m.random.seed(1)
        m.random.shuffle(a)
        return repr(a.tolist())

    want, got = both(run)
    assert got == want


@pytest.mark.parametrize("name", ["var", "std"])
@pytest.mark.parametrize("dtype", ["i4", "f4", "f8", "c16"])
def test_moment_about_a_given_mean(name, dtype):
    def run(m):
        a = m.arange(6, dtype=dtype).reshape(2, 3)
        mean = a.mean(axis=1, keepdims=True) + 1
        return getattr(m, name)(a, axis=1, mean=mean, ddof=1)

    want, got = both(run)
    np.testing.assert_allclose(np.asarray(got), want)
    assert got.dtype.str == want.dtype.str


@pytest.mark.parametrize("name", ["var", "std"])
def test_ddof_and_correction(name):
    raises_both(lambda m: getattr(m, name)([1, 2], ddof=1, correction=0), ValueError)
    same(lambda m: getattr(m, name)(m.arange(4.0), correction=1))


@pytest.mark.parametrize("dtype", ["i4", "f8", "S2", "?"])
def test_real_array_is_its_own_real_part(dtype):
    a = nu.zeros(3, dtype)
    assert a.real is a
    if dtype != "S2":
        assert a.conj() is a and a.conjugate() is a


def test_conjugate_out():
    def run(m):
        out = m.zeros(2, complex)
        assert m.array([1 + 2j, 3j]).conjugate(out) is out
        return out

    same(run)


def test_flags_compare():
    a = nu.zeros((2, 3))
    assert a.flags == nu.zeros((2, 3)).flags
    assert a.flags != a.T.flags


def test_matrix_power_beyond_64_bits():
    same(lambda m: m.linalg.matrix_power(m.array([[1, 1], [0, 1]]), 2**100 + 5))


def test_max_ulp_of_float16():
    a = nu.array([1.0, np.nan], "f2")
    nu.testing.assert_array_max_ulp(a, a)
    with pytest.raises(AssertionError):
        nu.testing.assert_array_max_ulp(a, a + nu.float16(0.01))


@pytest.mark.parametrize("value", [1.5, 1, True, 1j])
def test_scalar_never_equals_text(value):
    for m in (np, nu):
        x = m.array(value)[()]
        assert bool(x != "a") > bool(x == "a")


@pytest.mark.parametrize("m", [np, nu])
def test_scalar_class_getitem(m):
    for cls in (m.number, m.integer, m.floating, m.bool, m.datetime64, m.dtype):
        assert cls[typing.Any]
    assert m.complexfloating[typing.Any, typing.Any]
    for cls in (m.int8, m.float64, m.complex128, m.timedelta64, m.generic, m.str_):
        with pytest.raises(TypeError):
            cls[typing.Any]
    for args in ((), (int, int)):
        with pytest.raises(TypeError):
            m.number[args]
        with pytest.raises(TypeError):
            m.dtype[args]


@pytest.mark.parametrize("name", ["sum", "astype", "view", "item", "to_device", "__array_namespace__"])
def test_scalar_methods_have_the_array_signatures(name):
    assert inspect.signature(getattr(nu.generic, name)) == inspect.signature(getattr(nu.ndarray, name))


def test_scalar_to_device_and_buffer():
    x = nu.int8(1)
    assert x.to_device("cpu") is x
    with pytest.raises(BufferError, match="scalar buffer is readonly"):
        x.__buffer__(inspect.BufferFlags.WRITABLE)


def test_time_unit_in_brackets():
    assert nu.timedelta64(1, "[D]") == nu.timedelta64(1, "D")


def test_fromstring_of_bytes():
    same(lambda m: m.fromstring(b"1 2 3", dtype=int, sep=" "))


def test_tofile_of_text(tmp_path):
    for m in (np, nu):
        path = tmp_path / m.__name__
        with open(path, "w") as f:
            m.array([1.5, 2.0]).tofile(f, sep=",")
        assert path.read_text() == "1.5,2.0"


@pytest.mark.parametrize("dtype", ["M8[ns]", "m8[s]", "f2"])
def test_assert_equal_of_missing_values(dtype):
    nan = "NaT" if dtype != "f2" else np.nan
    a = nu.array([1, nan], dtype)
    nu.testing.assert_array_equal(a, a.copy())
    nu.testing.assert_equal(a, a.copy())
    with pytest.raises(AssertionError):
        nu.testing.assert_array_equal(a, nu.array([nan, 1], dtype))


def test_keywords_numpy_takes():
    a = nu.arange(3)
    assert nu.shares_memory(a, a, max_work=None)
    assert a.astype("f8", "K", "unsafe", False).dtype == np.float64


@pytest.mark.parametrize("name", ["int8", "float32", "float64", "complex128"])
def test_scalar_type_of_a_sequence_is_an_array(name):
    same(lambda m: getattr(m, name)([1, 2]))
    same(lambda m: getattr(m, name)(m.arange(3)))


def test_scalar_types_can_be_subclassed():
    for m in (np, nu):
        sub = type("sub", (m.int8,), {})
        assert sub(3) == 3 and (sub(3) + 1).dtype == m.int8


def test_float16_out_takes_broadcast_inputs():
    def run(m):
        out = m.zeros(3, "f2")
        m.add(m.float16(1), m.float16(2), out=out)
        return out

    same(run)


def test_scalars_copy_to_themselves():
    x = nu.float64(1.5)
    assert x.__copy__() is x and x.__deepcopy__(None) is x


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.eq, operator.lt, divmod])
def test_scalar_defers_to_array_ufunc_none(op):
    class Own(float):
        __array_ufunc__ = None

    for name in ("__radd__", "__rsub__", "__eq__", "__gt__", "__rdivmod__"):
        setattr(Own, name, lambda self, other: "own")
    for m in (np, nu):
        assert op(m.float64(1), Own(2)) == "own"


@pytest.mark.parametrize("name", ["var", "std"])
@pytest.mark.parametrize("shape, axis", [((3,), 0), ((), None)])
def test_moment_about_a_mean_writes_out(name, shape, axis):
    def run(m):
        out = m.zeros(shape)
        got = getattr(m, name)(m.arange(6.0).reshape(2, 3), axis=axis, mean=1.0, out=out)
        assert got is out
        return out

    same(run)


def test_moment_about_a_mean_writes_an_int_out():
    out = nu.zeros(3, int)
    assert nu.arange(6.0).reshape(2, 3).var(axis=0, mean=1.0, out=out) is out
    assert out.tolist() == [2, 4, 8]
    raises_both(lambda m: m.var(m.arange(6.0).reshape(2, 3), axis=0, mean=1.0, out=m.zeros((2, 3))), ValueError)


@pytest.mark.parametrize("dtype, mean", [("f4", 1.5), ("f2", 1.5), ("F", 1j), ("D", 1j), ("f8", 1j), ("i4", 1),
                                         ("i4", 1.5), ("?", 0.5), ("u1", 1)])
def test_moment_about_a_scalar_keeps_numpy_dtype(dtype, mean):
    same(lambda m: m.var(m.arange(4).astype(dtype), mean=mean))
    same(lambda m: m.std(m.arange(4).astype(dtype), mean=mean))


@pytest.mark.parametrize("kwargs", [{}, {"axis": 0}, {"axis": -1}, {"where": [True, False, True]}])
def test_moment_about_a_larger_mean_counts_the_array(kwargs):
    same(lambda m: m.var(m.arange(3.0), mean=m.zeros((2, 3)), **kwargs))


@pytest.mark.parametrize("dtype, mean", [("u1", 2), ("i1", 100)])
def test_moment_about_a_mean_in_integers(dtype, mean):
    same(lambda m: m.var(m.array([1, 3, 100], dtype), mean=getattr(m, m.dtype(dtype).name)(mean)))


def test_moment_about_a_mean_refuses():
    raises_both(lambda m: m.var(m.arange(4).astype("m8[s]"), mean=m.timedelta64(1, "s")), TypeError)
    raises_both(lambda m: m.var(m.array([True, False]), mean=True), TypeError)


@pytest.mark.parametrize("values, out", [([0.0, 1, 2], (2, 3)), ([1j, 2j], (2, 2))])
def test_conj_broadcasts_into_out(values, out):
    def run(m):
        a = m.array(values)
        o = m.zeros(out, a.dtype)
        assert a.conjugate(o) is o
        return o

    same(run)


def test_conj_refuses_an_unsafe_out():
    raises_both(lambda m: m.array([1j]).conj(m.zeros(1)), TypeError)
    raises_both(lambda m: m.arange(3.0).conj(m.zeros(3, int)), TypeError)
    raises_both(lambda m: m.arange(3).conj(m.zeros(2)), ValueError)


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")
def test_astype_without_subok_leaves_the_subclass():
    for m in (np, nu):
        a = m.matrix([[1, 2]])
        assert type(a.astype("f4", subok=False)) is m.ndarray
        assert type(m.arange(3).view(type=m.matrix).astype("f8", subok=False)) is m.ndarray
        same_dtype = a.astype(a.dtype, subok=False, copy=False)
        assert type(same_dtype) is m.ndarray and not m.shares_memory(a, same_dtype)
        assert type(a.astype("f4")) is m.matrix and a.astype(a.dtype, copy=False) is a


@pytest.mark.parametrize("op", ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"])
@pytest.mark.parametrize("a, b", [(2**200, -(2**200)), (2**64, 2**64), (2**64, 2**64 + 1), (2**63, 1)])
def test_huge_python_ints_compare_exactly(op, a, b):
    same(lambda m: getattr(m, op)(a, b))


@pytest.mark.parametrize("op, a, b", [("add", 2**63, 2**63), ("add", 2**63, 0), ("add", -1, 2**63),
                                      ("multiply", 2**64, 1), ("maximum", 2**63, 0), ("logical_and", 2**64, 1)])
def test_python_ints_past_int64_overflow(op, a, b):
    raises_both(lambda m: getattr(m, op)(a, b), OverflowError)


def test_python_ints_past_int64_in_float_loops():
    same(lambda m: m.divide(2**63, 1))
    same(lambda m: m.add(2**63, 1.5))


def test_array_method_errors_reach_the_caller():
    class Failing:
        def __array__(self, *args, **kwargs):
            raise NotImplementedError

    raises_both(lambda m: m.asarray(Failing()), NotImplementedError)
    raises_both(lambda m: m.dot(Failing(), Failing()), NotImplementedError)


def test_len_and_getitem_make_a_sequence():
    class Seq:
        def __len__(self):
            return 2

        def __getitem__(self, i):
            return [1, 2][i]

    same(lambda m: m.array(Seq()))


@pytest.mark.parametrize("shape", [lambda m: [2, 3], lambda m: m.array([2, 3]), lambda m: range(2, 4)])
def test_subarray_shape_from_a_sequence(shape):
    for m in (np, nu):
        assert m.dtype(("i4", shape(m))).shape == (2, 3)
        assert m.zeros(2, ("i4", shape(m))).shape == (2, 2, 3)


@pytest.mark.parametrize("name, value", [("bool", [1, 0]), ("bool", []), ("bytes_", [b"a", b"bc"]),
                                         ("bytes_", ["a"]), ("void", [b"a"]),
                                         ("int8", range(3)), ("float32", range(3)), ("bool", range(2))])
def test_more_scalar_types_of_a_sequence_are_arrays(name, value):
    same(lambda m: getattr(m, name)(value))


@pytest.mark.parametrize("left", [lambda m: m.arange(3), lambda m: m.float64(5)])
def test_operators_defer_to_a_higher_array_priority(left):
    class Ranked:
        __array_priority__ = 1000

        def __array__(self, *args, **kwargs):
            raise RuntimeError

        def __rmul__(self, other):
            return "rmul"

        def __rmatmul__(self, other):
            return "rmatmul"

        def __rdivmod__(self, other):
            return "rdivmod"

    for m in (np, nu):
        assert left(m) * Ranked() == "rmul"
        assert divmod(left(m), Ranked()) == "rdivmod"
        if m.ndim(left(m)):
            assert left(m) @ Ranked() == "rmatmul"
        with pytest.raises(TypeError):
            left(m) < Ranked()  # noqa: B015
        with pytest.raises(RuntimeError):
            m.multiply(left(m), Ranked())


def test_moment_about_a_masked_mean_takes_its_data():
    same(lambda m: float(m.var(m.arange(3.0), mean=m.ma.array(1.0))))


@pytest.mark.parametrize("name", ["str_", "bytes_"])
def test_text_scalar_types_have_a_signature(name):
    assert inspect.signature(getattr(nu, name)).parameters
    assert getattr(nu, name)("a" if name == "str_" else b"a") == getattr(np, name)("a" if name == "str_" else b"a")
