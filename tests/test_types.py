"""Type tables and queries, memory sharing, DLPack import, byteswap, scalar views and rounding, poly1d."""

import ctypes
import gc
import io
from contextlib import redirect_stdout

import numers as nr
import pytest
from test_tricks import check

np = pytest.importorskip("numpy")


def test_tables():
    chars = set(nr.typecodes["All"])
    assert chars == {c for c in np.typecodes["All"] if c not in "gGO"}
    for key, codes in nr.typecodes.items():
        assert codes == "".join(c for c in np.typecodes[key] if c in chars or c == "c"), key
        assert all(nr.dtype(c).name == np.dtype(c).name for c in codes)
    for name, cls in nr.sctypeDict.items():
        want = np.dtype(np.sctypeDict[name]).name
        # The long doubles of numers are doubles; only the name float128 is its binary128.
        ours = {"float128": "float128" if name == "float128" else "float64", "complex256": "complex128"}
        assert nr.dtype(cls).name == ours.get(want, want), name
    theirs = {t.__name__ for t in np.ScalarType} | {"float128"}  # NumPy calls its own `longdouble`
    assert {t.__name__ for t in nr.ScalarType} <= theirs and bool in nr.ScalarType and nr.bool in nr.ScalarType


@pytest.mark.parametrize("value", [
    "10", "-260", "3.1", "1e50", "1e10", "xp.arange(4.)", "xp.float64(3)", "xp.array(3.)", "xp.int64(-3)", "1j", "1e50j",
    "xp.inf", "complex(xp.inf, 0)", "True", "[1, 2]", "65000.", "64999.", "xp.float32(1e10)", "xp.complex64(1)", "3.4e38",
    "2**63", "xp.uint64(2**63)", "xp.int8(3)", "xp.bool(True)", "0"])
def test_min_scalar_type(value):
    check(f"xp.min_scalar_type({value}).name")


@pytest.mark.parametrize("code", [
    "xp.common_type().__name__", "xp.common_type(xp.ones(2, 'i4')).__name__", "xp.common_type(xp.ones(2, bool))",
    "xp.common_type(xp.ones(2, 'f2'), xp.ones(2, 'F')).__name__", "xp.common_type(xp.ones(1, 'f2')).__name__",
    "xp.common_type(xp.ones(2, 'F'), xp.ones(2, 'i8')).__name__", "xp.mintypecode(['d', 'f', 'S'])", "xp.mintypecode('fF')",
    "xp.mintypecode(xp.array([1.1, 2j]))", "xp.mintypecode('abceh', default='G')", "xp.mintypecode('dF')",
    "xp.mintypecode('bhi', 'hil')", "[xp.typename(c) for c in '?bBhHiIlLqQfdFD']", "xp.typename('zz')",
    "xp.mask_indices(3, xp.triu)", "xp.mask_indices(3, xp.tril, -1)", "xp.asarray_chkfinite([1, xp.inf])",
    "xp.asarray_chkfinite([1, 2], float)", "xp.asarray_chkfinite([xp.nan])", "xp.little_endian"])
def test_queries(code):
    check(code)


def test_can_cast_takes_foreign_arrays():
    assert nr.can_cast(np.ones(2, "i2"), "i4") and not nr.can_cast(np.ones(2), "f4")
    assert nr.can_cast(np.int8, np.int64) and not nr.can_cast(np.float64, nr.int64)


def test_bufsize():
    assert nr.getbufsize() == 8192
    try:
        for size in ("4096", "4096", "1", "17", "10**8", "1.5", "-1"):
            check(f"xp.setbufsize({size})")
    finally:
        nr.setbufsize(8192), np.setbufsize(8192)


def test_show():
    out = io.StringIO()
    with redirect_stdout(out):
        nr.show_config(), nr.show_runtime()
    assert "numers" in out.getvalue() and "numers" in nr.show_config(mode="dicts")


VIEWS = ["a", "a[1:]", "a[::2]", "a[1::2]", "a[:1]", "a[2:]", "a[::-1]", "a[:0]", "a.reshape(4, 5)[:, 0]", "a.reshape(4, 5)[:, 1:3]",
         "a.reshape(4, 5).T[3:]", "a.reshape(4, 5)[::2, ::2]", "a.view('i4')[1::2]", "a.view('i4')[2::4]", "a.view('i1')[9:10]",
         "xp.broadcast_to(a[3], (2, 2))", "xp.broadcast_to(a[3:4], (5, 1))"]


@pytest.mark.parametrize("x", VIEWS)
def test_sharing(x):
    for y in VIEWS:
        check(f"xp.shares_memory({x}, {y})", a=lambda xp: xp.arange(20, dtype="i8"))
        check(f"xp.may_share_memory({x}, {y})", a=lambda xp: xp.arange(20, dtype="i8"))


def test_sharing_foreign_memory():
    a = np.arange(6)
    assert nr.shares_memory(a[:3], a[2:]) and not nr.shares_memory(a[:3], a[3:])
    assert nr.shares_memory(nr.asarray(a), a) and not nr.shares_memory(nr.array(a), a)


@pytest.mark.parametrize("dtype", ["?", "i1", "u2", "i4", "u8", "f2", "f4", "f8", "F", "D"])
def test_dlpack_from_numpy(dtype):
    a = np.arange(24).astype(dtype).reshape(2, 3, 4)
    for x in (a, a.T, a[:, ::-1, 1::2], a[1, 2, 3:], a[0, 0, 0, ...], a[:0]):
        b = nr.from_dlpack(x)
        assert (b.shape, b.dtype.name) == (x.shape, x.dtype.name) and b.flags.writeable
        assert b.tolist() == x.tolist()
    nr.from_dlpack(a)[0, 0, 0] = 1
    assert a[0, 0, 0] == 1


class Legacy:
    """A producer from before DLPack 1.0: no arguments, and no read-only flag."""

    def __init__(self, a):
        self.a = a

    def __dlpack__(self):
        return self.a.__dlpack__()


def test_dlpack_flags_and_errors():
    a = np.arange(3)
    copy = nr.from_dlpack(a, copy=True)
    copy[0] = 7
    assert a[0] == 0 and nr.from_dlpack(a, device="cpu").tolist() == [0, 1, 2]
    legacy = nr.from_dlpack(Legacy(a))
    assert legacy.tolist() == [0, 1, 2] and not legacy.flags.writeable
    with pytest.raises(ValueError):
        legacy.flags.writeable = True
    a.flags.writeable = False
    assert not nr.from_dlpack(a).flags.writeable
    with pytest.raises(ValueError, match="Device not understood"):
        nr.from_dlpack(a, device="gpu")
    with pytest.raises(TypeError):
        nr.from_dlpack(Legacy(a), copy=True)
    with pytest.raises(AttributeError):
        nr.from_dlpack(5)

    class Once:
        capsule = nr.arange(3).__dlpack__()

        def __dlpack__(self):
            return self.capsule
    assert nr.from_dlpack(Once()).tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="unused capsule"):
        nr.from_dlpack(Once())


class DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32),
                ("ndim", ctypes.c_int32), ("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16),
                ("shape", ctypes.POINTER(ctypes.c_int64)), ("strides", ctypes.POINTER(ctypes.c_int64)),
                ("byte_offset", ctypes.c_uint64)]


class Managed(ctypes.Structure):
    pass


DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(Managed))
Managed._fields_ = [("t", DLTensor), ("ctx", ctypes.c_void_p), ("deleter", DELETER)]


class Producer:
    """A hand-made legacy tensor that counts the calls of its deleter."""

    def __init__(self, **change):
        self.deleted = 0
        self.data = (ctypes.c_int32 * 6)(*range(6))
        self.shape = (ctypes.c_int64 * 2)(*change.pop("shape", (2, 2)))
        self.managed = Managed(DLTensor(ctypes.addressof(self.data), 1, 0, 2, 0, 32, 1, self.shape, None, 4))
        self.managed.deleter = DELETER(self.delete)
        for name, value in change.items():
            setattr(self.managed.t, name, value)

    def delete(self, _):
        self.deleted += 1

    def __dlpack__(self):
        new = ctypes.pythonapi.PyCapsule_New
        new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        return new(ctypes.addressof(self.managed), b"dltensor", None)


def test_dlpack_deleter_runs_once():
    p = Producer()
    a = nr.from_dlpack(p)
    assert a.tolist() == [[1, 2], [3, 4]]  # no strides: C order, from the byte offset
    view = a[1]
    del a
    gc.collect()
    assert p.deleted == 0 and view.tolist() == [3, 4]
    del view
    gc.collect()
    assert p.deleted == 1
    empty = Producer(shape=(0, 2), data=None)
    assert nr.from_dlpack(empty).shape == (0, 2) and empty.deleted == 1
    unaligned = Producer(byte_offset=1, shape=(1, 1))
    assert nr.from_dlpack(unaligned).shape == (1, 1) and unaligned.deleted == 1  # copied
    null = Producer(data=None, byte_offset=0)
    with pytest.raises(ValueError, match="(?i)null"):
        nr.from_dlpack(null)
    assert null.deleted == 1


@pytest.mark.parametrize("change", [{"device_type": 2}, {"lanes": 2}, {"bits": 33}, {"bits": 128}, {"code": 4}, {"ndim": 65},
                                    {"ndim": -1}, {"shape": (-1, 2)}, {"shape": (2**62, 2**62)}])
def test_dlpack_refuses(change):
    p = Producer(**change)
    with pytest.raises(BufferError):
        nr.from_dlpack(p)
    assert p.deleted == 0  # refused before the tensor was taken over


@pytest.mark.parametrize("dtype", ["?", "i1", "u2", "i4", "f2", "f8", "F", "D"])
def test_byteswap(dtype):
    for x in ("", "[::2, ::-1]", ".T"):
        check(f"a{x}.byteswap()", a=lambda xp: xp.arange(12).reshape(3, 4).astype(dtype))
    a = nr.arange(3, dtype="i4")
    assert a.byteswap(inplace=True) is a and a.byteswap().tolist() == [0, 1, 2]
    check("a.flags.writeable = False; a.byteswap(True)", a=lambda xp: xp.arange(3))


def test_device():
    for code in ("a.device", "a.to_device('cpu') is a", "a.to_device('gpu')", "a.to_device('cpu', stream=1)"):
        check(code, a=lambda xp: xp.arange(3))


@pytest.mark.parametrize("code", [
    "xp.float64(1).view('i8')", "xp.int64(1).view('i4')", "xp.float32(1).view(xp.int32)", "xp.float64(1).view()",
    "xp.int8(-1).view('u1')", "xp.int8(1).view(bool)", "xp.complex64(1j).view('i8')", "xp.arange(6).reshape(2, 3).T.view('i4')",
    "round(xp.float64(2.5))", "round(xp.float64(2.55), 1)", "round(xp.float32(2.5))", "round(xp.float32(2.55), 1)",
    "round(xp.int8(3))", "round(xp.int64(15), -1)", "round(xp.int64(15), 0)",
    "round(xp.float64('nan'))", "round(xp.float64('inf'))", "round(xp.float64(1e30))", "round(xp.float64(1.5), None)",
    "round(xp.float16(1.25), 1)", "xp.astype(xp.float64(1.5), int)"])
def test_scalars(code):
    check(code)


def test_no_round():
    for x in (nr.bool(True), nr.complex64(1), nr.complex128(1)):
        with pytest.raises(TypeError):
            round(x)


@pytest.mark.parametrize("code", [
    "str(p)", "str(q)", "str(-q)", "str(xp.poly1d([1.5, -2j, 3 + 4j]))", "str(xp.poly1d(0))", "str(xp.poly1d([1, 0, 0]))",
    "str(xp.poly1d(range(1, 14)))", "repr(xp.poly1d([1., 2.]))", "str(xp.poly1d([1, 2], variable='z'))", "p(2)", "p(xp.array([1., 2.]))",
    "p(q).c.tolist()", "(p * q).c.tolist()", "(p * 2).c", "(2 * p).c", "(p + q).c.tolist()", "(1 + p).c.tolist()", "(p - q).c.tolist()",
    "(5 - q).c.tolist()", "(p ** 3).c.tolist()", "(p ** 0).c.tolist()", "p ** -1", "p ** 1.5", "[x.c.tolist() for x in p / q]",
    "(p / 2).c", "[x.c.tolist() for x in [5] / q]", "p == xp.poly1d([0, 1, 2, 3])", "p == q", "p != q", "p == 3", "p[0]", "p[5]", "p[-1]",
    "p.order", "len(p)", "list(p)", "p.integ().c.tolist()", "p.integ(2, [6, 5]).c.tolist()", "p.deriv().c.tolist()", "q.r",
    "xp.poly1d([1, 2], True).c", "xp.poly1d([[1]])", "xp.array(p)", "p[4] = 7; a = p.c", "p[0] = 7; a = p.c", "p[-1] = 7; a = p",
    "p.coeffs *= 2; a = p.c", "p.coeffs = [1]; a = p", "xp.poly1d(p, variable='y').variable", "xp.polyval(p, 2)"])
def test_poly1d(code):
    check(code, p=lambda xp: xp.poly1d([1., 2, 3]), q=lambda xp: xp.poly1d([1., -2]))
