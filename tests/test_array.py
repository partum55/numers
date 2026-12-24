"""numers.Array, its dtypes and scalars, checked against NumPy (the oracle, and for interop)."""

import gc
import pickle
import subprocess
import sys
import textwrap
import warnings

import numers as nr
import numpy as np
import pytest


def same(ours, theirs):
    """Same values, dtype and shape as the NumPy result."""
    theirs = np.asarray(theirs)
    assert nr.dtype(ours.dtype) == theirs.dtype.str
    assert np.asarray(ours).tolist() == theirs.tolist() and np.shape(np.asarray(ours)) == theirs.shape


def test_no_numpy_needed():
    code = textwrap.dedent("""
        import sys
        sys.modules["numpy"] = None
        import numers as nr
        a = nr.array([[1, 2, 3], [4, 5, 6]], dtype="int8")
        assert ((a + 1) * 2)[1, ::2].tolist() == [10, 14]
        assert repr(a.T) == "array([[1, 4],\\n       [2, 5],\\n       [3, 6]], dtype=int8)"
        assert type(a[0, 0]) is nr.int8 and repr(nr.float64(2.5)) == "numers.float64(2.5)"
        assert a.sum() == 21 and pickle_ok(a)
        try:
            nr.lib.tracemalloc_domain
        except AttributeError as e:
            assert "not implemented yet" in str(e)
        else:
            raise AssertionError
    """).replace("pickle_ok(a)", "__import__('pickle').loads(__import__('pickle').dumps(a)).tolist() == a.tolist()")
    done = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_sequences_and_dtype_discovery():
    for obj in ([1, 2], [1, 2.5], [True, 2], [1j, 1], [[1, 2], [3, 4]], [], [[], []], [2**63], [-1, 2**63],
                (1, (2, 3))[1:], 3.5, True):
        same(nr.array(obj), np.array(obj))
    same(nr.array([1.7, -2.2], dtype="int32"), np.array([1.7, -2.2], dtype="int32"))
    same(nr.array(range(4)), np.array(range(4)))
    same(nr.array([nr.int8(1), nr.int8(2)]), np.array([np.int8(1), np.int8(2)]))
    with pytest.raises(ValueError, match="inhomogeneous shape after 1 dimensions"):
        nr.array([[1, 2], [3]])
    with pytest.raises(OverflowError, match="out of bounds for uint8"):
        nr.array([300], dtype=nr.uint8)
    with pytest.raises(TypeError):
        nr.array([object()])


def test_memoryview_round_trip():
    a = nr.arange(6.0).reshape(2, 3)
    m = memoryview(a)
    assert (m.format, m.shape, m.strides, m.readonly) == ("d", (2, 3), (24, 8), False)
    m[1, 2] = 50.0
    assert a[1, 2] == 50.0
    a[0, 0] = -1.0
    assert m[0, 0] == -1.0
    b = nr.asarray(m)
    assert b.base is m and b.tolist() == a.tolist()
    b[0, 1] = 7.0
    assert a[0, 1] == 7.0
    assert memoryview(a.T).strides == (8, 24)
    ro = nr.asarray(memoryview(b"\x01\x00\x00\x00\x00\x00\x00\x00").cast("q"))
    assert ro.tolist() == [1] and not ro.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        ro[0] = 2
    with pytest.raises(ValueError, match="WRITEABLE"):
        ro.flags.writeable = True
    assert memoryview(ro).readonly
    with pytest.raises(TypeError, match="read-only"):
        memoryview(ro)[0] = 2


def test_held_memoryview_keeps_memory():
    a = nr.arange(1000.0)
    m = memoryview(a)
    del a
    gc.collect()
    assert m[999] == 999.0 and m.tolist()[:3] == [0.0, 1.0, 2.0]


def test_numpy_views_our_memory():
    a = nr.arange(6).reshape(2, 3)
    n = np.asarray(a)
    assert n.dtype == np.int64 and n.shape == (2, 3)
    n[0, 0] = 42
    assert a[0, 0] == 42
    a[1, 1] = -5
    assert n[1, 1] == -5
    assert np.asarray(a[:, ::2]).tolist() == [[42, 2], [3, 5]]
    assert np.shares_memory(np.asarray(a.T), n) and a.to_numpy().base is not None
    c = nr.array([1 + 2j, 3j])
    assert np.asarray(c).tolist() == [1 + 2j, 3j]
    same(nr.array([True, False]), np.array([True, False]))


def test_dlpack():
    a = nr.arange(12.0).reshape(3, 4)[:, 1:]
    n = np.from_dlpack(a)  # read-only: a legacy capsule cannot say whether it may be written
    assert n.tolist() == np.arange(12.0).reshape(3, 4)[:, 1:].tolist()
    a[0, 0] = 99.0
    assert n[0, 0] == 99.0
    assert a.__dlpack_device__() == (1, 0)
    del a
    gc.collect()
    assert n[2, 2] == 11.0
    assert np.from_dlpack(nr.array([True, False])).tolist() == [True, False]
    ro = nr.arange(3)
    ro.flags.writeable = False
    with pytest.raises(BufferError):
        ro.__dlpack__()


def test_our_view_of_numpy_memory():
    n = np.arange(12, dtype=np.float32).reshape(3, 4)
    a = nr.asarray(n)
    assert a.base is n and a.dtype == "float32" and not a.flags.owndata
    a[0, 0] = 5.0
    assert n[0, 0] == 5.0
    rev = nr.asarray(n[::-1, ::2])
    assert rev.tolist() == n[::-1, ::2].tolist() and rev.strides == n[::-1, ::2].strides
    n.flags.writeable = False
    assert not nr.asarray(n).flags.writeable
    assert nr.asarray(n, dtype="float64").base is None
    with pytest.raises(ValueError, match="avoid copy"):
        nr.asarray(n, dtype="float64", copy=False)
    assert nr.array(n).base is None and nr.asarray(a) is a
    weird = np.frombuffer(b"\x00" + np.arange(3.0).tobytes(), dtype=np.float64, offset=1)
    assert nr.asarray(weird).tolist() == [0.0, 1.0, 2.0]

    class Interface:
        def __init__(self, arr):
            self.arr = arr
            self.__array_interface__ = arr.__array_interface__

    i = nr.asarray(Interface(np.arange(4, dtype=np.int16)[::-1]))
    assert i.tolist() == [3, 2, 1, 0] and i.dtype == "int16"


def test_dtype():
    f8 = nr.dtype("float64")
    for spec in ("f8", "<f8", "float64", "d", float, nr.float64, np.float64, np.dtype("f8"), f8):
        assert nr.dtype(spec) == f8 and f8 == spec
    assert nr.dtype(int) == "int64" and nr.dtype(bool) == "?" and nr.dtype(complex) == "complex128"
    assert repr(f8) == "dtype('float64')" and str(nr.dtype("i1")) == "int8"
    for name in ("bool", "int8", "uint16", "int64", "float32", "complex64", "complex128"):
        ours, theirs = nr.dtype(name), np.dtype(name)
        assert (ours.name, ours.kind, ours.char, ours.itemsize, ours.str, ours.byteorder, ours.alignment) == (
            theirs.name, theirs.kind, theirs.char, theirs.itemsize, theirs.str, theirs.byteorder, theirs.alignment)
        assert ours.type is getattr(nr, name)
    assert f8 != "f4" and f8 != None and hash(f8) == hash(nr.dtype("d"))
    assert pickle.loads(pickle.dumps(f8)) == f8
    with pytest.raises(TypeError, match="not understood"):
        nr.dtype("xyz")


def test_scalars():
    a = nr.array([1.5, 2.0])
    assert type(a[0]) is nr.float64 and isinstance(a[0], float) and isinstance(a[0], nr.floating)
    assert isinstance(nr.complex128(1j), complex) and not isinstance(nr.float32(1), float)
    assert a[0] == 1.5 and hash(a[0]) == hash(1.5) and a[0].item() == 1.5 and type(a[0].item()) is float
    assert hash(nr.float32(0.1)) == hash(float(np.float32(0.1)))
    for ours, theirs in [(nr.float64(1.0), np.float64(1.0)), (nr.float32(0.1), np.float32(0.1)),
                         (nr.int8(-3), np.int8(-3)), (nr.uint64(2**64 - 1), np.uint64(2**64 - 1)),
                         (nr.complex128(1 - 2j), np.complex128(1 - 2j)), (nr.complex64(1 + 2j), np.complex64(1 + 2j)),
                         (nr.bool(True), np.bool(True)), (nr.float64("nan"), np.float64("nan"))]:
        assert repr(ours) == repr(theirs).replace("np.", "numers."), (ours, theirs)
        assert str(ours) == str(theirs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert nr.int8(127) + nr.int8(1) == np.int8(127) + np.int8(1) == -128
        assert type(nr.int8(127) + nr.int8(1)) is nr.int8
    assert nr.float32(0.1) + nr.float32(0.2) == np.float32(0.1) + np.float32(0.2)
    assert type(nr.float32(1) + 1.0) is nr.float32 and type(nr.int8(1) + 1) is nr.int8
    assert type(nr.float64(1.0) * 2) is nr.float64 and type(nr.float64(1.0) < 2) is nr.bool
    assert nr.int8(1.7) == 1 and nr.bool_ is nr.bool and nr.intp is nr.int64 and nr.double is nr.float64
    assert int(nr.uint8(200)) == 200 and [10, 20][nr.int8(1)] == 20 and divmod(nr.int64(7), 2) == (3, 1)
    with pytest.raises(OverflowError, match="Python integer 300 out of bounds for int8"):
        nr.int8(300)
    assert pickle.loads(pickle.dumps(nr.int16(-7))) == nr.int16(-7)
    s = nr.array([[1, 2]]).sum()
    assert type(s) is nr.int64 and s == 3 and s.ndim == 0 and s.shape == () and s.itemsize == 8


def test_nep50():
    i8 = nr.array([1, 2], dtype="int8")
    assert (i8 + 1).dtype == "int8" and (1 + i8).dtype == "int8"
    assert (i8 + 1.0).dtype == "float64" and (i8 + nr.float32(1)).dtype == "float32"
    assert (nr.array([1.0], dtype="float32") * 2.0).dtype == "float32"
    assert (i8 + nr.int16(1)).dtype == "int16" and (i8 + 1j).dtype == "complex128"
    assert (nr.array([True]) + 1).dtype == "int64"
    assert (nr.array([1], dtype="uint64") + 2**63).tolist() == [2**63 + 1]
    with pytest.raises(OverflowError, match="Python integer 300 out of bounds for uint8"):
        nr.array([1], dtype=nr.uint8) + 300
    with pytest.raises(OverflowError):
        nr.array([1]) + 2**63


def test_operators():
    x, y = nr.array([[1.0, -2.0], [3.5, 4.0]]), nr.array([2.0, 3.0])
    nx, ny = np.asarray(x).copy(), np.asarray(y).copy()
    for f in [lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, lambda a, b: a / b, lambda a, b: a // b,
              lambda a, b: a % b, lambda a, b: a ** b, lambda a, b: b - a, lambda a, b: 2.0 ** a, lambda a, b: a @ a,
              lambda a, b: a < b, lambda a, b: a == b, lambda a, b: -a, lambda a, b: abs(a), lambda a, b: +a,
              lambda a, b: divmod(a, b)[1], lambda a, b: 3 // a]:
        same(f(x, y), f(nx, ny))
    i, ni = nr.array([5, 6, 7]), np.array([5, 6, 7])
    for f in [lambda a: a & 3, lambda a: a | 8, lambda a: a ^ a, lambda a: ~a, lambda a: a << 2, lambda a: 64 >> a]:
        same(f(i), f(ni))
    with pytest.raises(TypeError, match="boolean negative"):
        -nr.array([True])
    with pytest.raises(TypeError, match="bitwise_and"):
        x & x
    with pytest.raises(ValueError, match="negative integer powers"):
        i ** -1
    with pytest.raises(ValueError, match="matmul: Input operand 1"):
        x @ 2.0
    with pytest.raises(TypeError):
        x + object()


def test_in_place():
    a = nr.arange(4)
    a += 2
    a *= a
    assert a.tolist() == [4, 9, 16, 25]
    v = a[::2]
    v -= 1
    assert a.tolist() == [3, 9, 15, 25]
    with pytest.raises(TypeError, match="Cannot cast ufunc 'add' output from dtype\\('float64'\\) to dtype\\('int64'\\)"):
        a += 1.5
    with pytest.raises(TypeError):
        np.arange(4).__iadd__(1.5)
    f = nr.zeros(3, dtype="float32")
    f += 1
    assert f.dtype == "float32" and f.tolist() == [1.0, 1.0, 1.0]


def test_indexing():
    n = np.arange(24).reshape(2, 3, 4)
    a = nr.asarray(n.copy())
    for key in [1, -1, (1, 2), (1, 2, 3), slice(None, None, -1), (Ellipsis, 1), (None, 0), (0, None, slice(1, 3)),
                ([0, 1], [2, 0]), (slice(None), [2, 0]), n % 2 == 0, (0, n[0, :, 0] > 3), [], ()]:
        nkey = key
        ours = a[key]
        theirs = n[nkey]
        if isinstance(theirs, np.ndarray):
            same(ours, theirs)
        else:
            assert type(ours).__name__ == type(theirs).__name__ and ours == theirs
    assert a[0, 0, 0].dtype == "int64" and a[0, :, 0].base is a and a[[0]].base is None
    with pytest.raises(IndexError, match="out of bounds"):
        a[5]
    with pytest.raises(IndexError, match="only integers"):
        a[1.0]
    a[0, :, 0] = [100, 200, 300]
    a[a > 20] = 0
    b = a.copy()
    b[...] = 7
    n2 = n.copy()
    n2[0, :, 0] = [100, 200, 300]
    n2[n2 > 20] = 0
    same(a, n2)
    assert b.tolist() == np.full((2, 3, 4), 7).tolist()
    with pytest.raises(OverflowError):
        nr.zeros(2, dtype="uint8")[0] = 256
    with pytest.raises(ValueError, match="NaN"):
        nr.zeros(2, dtype="int64")[0] = float("nan")
    assert [x for x in nr.arange(3)] == [0, 1, 2] and len(nr.zeros((5, 2))) == 5
    with pytest.raises(TypeError, match="0-d"):
        iter(nr.array(1.0))


def test_attributes():
    n = np.arange(24, dtype=np.int32).reshape(2, 3, 4).transpose(1, 0, 2)[:, ::-1]
    a = nr.asarray(n)
    assert (a.shape, a.ndim, a.size, a.itemsize, a.nbytes, a.strides) == (n.shape, n.ndim, n.size, n.itemsize,
                                                                         n.nbytes, n.strides)
    assert a.T.shape == n.T.shape and a.mT.shape == n.mT.shape and a.T.base is a
    for flag in ("C_CONTIGUOUS", "F_CONTIGUOUS", "WRITEABLE", "ALIGNED"):
        assert a.flags[flag] == n.flags[flag]
    c = nr.array([1 + 2j, 3 - 4j])
    c.imag[0] = 9
    assert c.real.tolist() == [1, 3] and c.tolist() == [1 + 9j, 3 - 4j] and not nr.zeros(2).imag.flags.writeable
    assert nr.zeros((2, 3), order="F").flags.f_contiguous and isinstance(c.data, memoryview)
    z = nr.zeros(6)
    with pytest.warns(DeprecationWarning):
        z.shape = (2, -1)
    assert z.shape == (2, 3)
    with pytest.raises(AttributeError, match="Incompatible shape"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z.T.shape = 6
    w = nr.arange(3)
    w.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        w[0] = 1
    w.flags.writeable = True
    w[0] = 1
    with pytest.raises(TypeError):
        hash(w)


def test_conversions():
    assert bool(nr.array([2])) and not bool(nr.array(0.0))
    with pytest.raises(ValueError, match="more than one element"):
        bool(nr.arange(2))
    with pytest.raises(ValueError, match="empty"):
        bool(nr.array([]))
    assert int(nr.array(3.7)) == 3 and float(nr.array(2)) == 2.0 and complex(nr.array(1j)) == 1j
    with pytest.raises(TypeError, match="only 0-dimensional"):
        int(nr.array([3]))
    assert [1, 2, 3][nr.array(1)] == 2
    with pytest.raises(TypeError, match="integer scalar"):
        [1][nr.array(0.0)]
    assert format(nr.array(1.25), ".1f") == "1.2" and f"{nr.arange(2)}" == "[0 1]"
    a = nr.arange(6).reshape(2, 3)
    assert a.item(4) == 4 and a.item(1, 2) == 5 and type(nr.array([2.5]).item()) is float
    with pytest.raises(ValueError, match="size 1"):
        a.item()
    assert a.tolist() == [[0, 1, 2], [3, 4, 5]] and type(nr.array([True]).tolist()[0]) is bool
    assert a.tobytes() == np.arange(6).reshape(2, 3).tobytes()
    assert a.T.tobytes() == np.arange(6).reshape(2, 3).T.tobytes()
    assert 4 in a and 7 not in a


def test_methods():
    n = np.arange(12.0).reshape(3, 4)
    a = nr.asarray(n.copy())
    same(a.astype("int8"), n.astype("int8"))
    with pytest.raises(TypeError, match="according to the rule 'safe'"):
        a.astype("int64", casting="safe")
    assert a.astype("float64", copy=False) is a and a.astype("float64").base is None
    same(a.reshape(4, 3), n.reshape(4, 3))
    same(a.reshape((2, -1)), n.reshape((2, -1)))
    same(a.T.reshape(12), n.T.reshape(12))
    assert a.reshape(2, 6).base is a
    with pytest.raises(ValueError, match="cannot reshape array of size 12 into shape \\(5,\\)"):
        a.reshape(5)
    same(a.view("int64"), n.view("int64"))
    same(a.view("int32"), n.view("int32"))
    same(a.transpose(), n.transpose())
    same(nr.zeros((2, 3, 4)).transpose(1, 0, 2), np.zeros((2, 3, 4)).transpose(1, 0, 2))
    same(nr.zeros((2, 3, 4)).transpose((2, 0, 1)), np.zeros((2, 3, 4)).transpose((2, 0, 1)))
    same(a.sum(axis=0), n.sum(axis=0))
    same(a.sum(axis=(0, 1), keepdims=True), n.sum(axis=(0, 1), keepdims=True))
    same(nr.array([1, 2], dtype="int8").sum(dtype="float32"), np.array([1, 2], dtype="int8").sum(dtype="float32"))
    out = nr.zeros(4)
    assert a.sum(axis=0, out=out) is out and out.tolist() == n.sum(axis=0).tolist()
    with pytest.raises(nr.exceptions.AxisError):
        a.sum(axis=2)
    b = a.copy(order="F")
    assert b.flags.f_contiguous and b.base is None and b.tolist() == a.tolist()
    f = nr.zeros(3, dtype="int16")
    f.fill(7)
    assert f.tolist() == [7, 7, 7]
    import copy
    assert copy.deepcopy(a).tolist() == a.tolist() and copy.copy(a).base is None


def test_creation():
    same(nr.zeros((2, 3), dtype="int8"), np.zeros((2, 3), dtype="int8"))
    same(nr.ones(3), np.ones(3))
    same(nr.empty(0), np.empty(0))
    same(nr.full((2, 2), 3), np.full((2, 2), 3))
    same(nr.full(3, 1.5, dtype="float32"), np.full(3, 1.5, dtype="float32"))
    same(nr.arange(5), np.arange(5))
    same(nr.arange(1, 2, 0.25), np.arange(1, 2, 0.25))
    same(nr.arange(10, 0, -3), np.arange(10, 0, -3))
    same(nr.ascontiguousarray(nr.arange(6).reshape(2, 3).T), np.ascontiguousarray(np.arange(6).reshape(2, 3).T))
    assert nr.ascontiguousarray(3.0).shape == (1,) and nr.array(1, ndmin=3).shape == (1, 1, 1)
    assert nr.newaxis is None and nr.pi == np.pi and nr.euler_gamma == np.euler_gamma
    a = nr.arange(3)
    assert nr.asanyarray(a) is a
    a = nr.Array((2, 3), dtype="int16")
    assert a.shape == (2, 3) and a.dtype == "int16"
    with pytest.raises(AttributeError, match="numers.lib.tracemalloc_domain is not implemented yet"):
        nr.lib.tracemalloc_domain
    with pytest.raises(AttributeError, match="^module 'numers' has no attribute 'not_a_numpy_function'$"):
        nr.not_a_numpy_function
    with pytest.raises(AttributeError, match="^module 'numers.linalg' has no attribute 'nrom'$"):
        nr.linalg.nrom
    with pytest.raises(AttributeError, match="numers.random.test is not in numers by design"):
        nr.random.test
    assert nr.ndarray is nr.Array and nr.Array.__name__ == "Array" and isinstance(nr.zeros(2), nr.ndarray)


def test_repr_and_str_match_numpy():
    for obj in [np.arange(5), np.arange(6.0).reshape(2, 3) / 3, np.array([1e-10, 1.0, 1e10]),
                np.array([True, False]), np.zeros((0, 3)), np.array(3.5), np.arange(2000), np.array([np.nan, np.inf]),
                np.array([1 + 2j, -1j]), np.arange(4, dtype=np.uint8), np.ones((2, 2, 2), dtype=np.float32)]:
        a = nr.asarray(obj)
        assert repr(a) == repr(obj) and str(a) == str(obj)


def test_pickle():
    for obj in [nr.arange(6.0).reshape(2, 3).T, nr.array([1 + 1j]), nr.zeros((0, 2), dtype="int8"), nr.array(True)]:
        back = pickle.loads(pickle.dumps(obj))
        assert type(back) is nr.Array and back.dtype == obj.dtype and back.tolist() == obj.tolist()
        assert back.shape == obj.shape


def test_floating_point_errors():
    with pytest.warns(RuntimeWarning, match="divide by zero encountered in divide"):
        nr.array([1.0]) / 0
    with pytest.warns(RuntimeWarning, match="invalid value encountered in divide"):
        nr.array([0.0]) / 0
    with pytest.warns(RuntimeWarning, match="divide by zero encountered in floor_divide"):
        assert (nr.array([1]) // 0).tolist() == [0]
    with pytest.warns(RuntimeWarning, match="divide by zero encountered in scalar divide"):
        nr.float64(1.0) / 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning):
            nr.array([1.0]) / 0
        nr.array([1.0]) / 2


def test_aliasing_and_borrows():
    a = nr.arange(5)
    a += a
    a[1:] = a[:-1]
    assert a.tolist() == [0, 0, 2, 4, 6]
    b = nr.arange(4.0)
    b[::-1] += b
    assert b.tolist() == [3.0, 3.0, 3.0, 3.0]
