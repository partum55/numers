"""Every ufunc as an object: reductions, reduceat, attributes and the generalized ufuncs, against NumPy."""

import inspect
import pickle
import warnings

import numers as nr
import pytest
from test_tricks import check

np = pytest.importorskip("numpy")

DATA = {"?": [[1, 0, 1], [0, 0, 1]], "b": [[5, -3, 2], [7, 1, 4]], "i": [[5, -3, 2], [7, 1, 4]],
        "Q": [[5, 3, 2], [7, 1, 4]], "e": [[1.5, 2, 3], [0.5, 4, 2]], "d": [[1.5, 2, 3], [0.5, 4, 2.25]],
        "D": [[1 + 2j, 2, 3], [0.5, 4j, 2]]}
BINARY = [n for n in nr._numers._ufuncs() if getattr(np, n).nin == 2 and getattr(np, n).nout == 1
          and getattr(np, n).signature is None and n != "ldexp"]
# NumPy 2.5's vector loops combine these wrongly along a contiguous axis (the result ignores elements).
NO_AXIS_1 = {"power", "float_power", "arctan2"}


def outcome(f, xp):
    with warnings.catch_warnings(), np.errstate(all="ignore"), nr.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            r = f(xp)
        except (TypeError, ValueError, IndexError) as e:
            return isinstance(e, TypeError), isinstance(e, IndexError)
        return np.asarray(r)


def agree(f):
    ours, theirs = outcome(f, nr), outcome(f, np)
    if isinstance(theirs, tuple) or isinstance(ours, tuple):
        assert ours == theirs
        return
    assert (ours.dtype, ours.shape) == (theirs.dtype, theirs.shape)
    if theirs.dtype.kind in "fc":
        np.testing.assert_allclose(ours, theirs, rtol=1e-2 if theirs.dtype.char == "e" else 1e-6)
    else:
        np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("name", BINARY)
@pytest.mark.parametrize("code", DATA)
def test_reductions(name, code):
    def on(method, *args, **kwargs):
        return lambda xp: getattr(getattr(xp, name), method)(xp.array(DATA[code], code), *args, **kwargs)

    for axis in (0, None, (0, 1), (), 5) + (() if name in NO_AXIS_1 else (1,)):
        agree(on("reduce", axis=axis, keepdims=True))
    agree(on("reduce", initial=1))
    agree(on("reduce", dtype="d"))
    agree(on("accumulate"))
    agree(on("accumulate", axis=(0, 1)))
    agree(on("reduceat", [0, 1, 0]))
    agree(on("reduceat", [0, 2]))
    agree(lambda xp: getattr(xp, name).reduce(xp.array(DATA[code], code), where=xp.array([True, False, True])))
    agree(lambda xp: getattr(xp, name).reduce(xp.zeros((0, 3), code)))

    def out(xp):
        o = xp.zeros(3, "d")
        assert getattr(xp, name).reduce(xp.array(DATA[code], code), out=o) is o
        return o
    agree(out)


@pytest.mark.parametrize("name", nr._numers._ufuncs())
def test_attributes(name):
    ours, theirs = getattr(nr, name), getattr(np, name)
    for attr in ("nin", "nout", "nargs", "identity", "signature", "__name__", "__qualname__"):
        assert getattr(ours, attr) == getattr(theirs, attr) or theirs.identity != theirs.identity
    times = "" if name == "isnat" else "Mm"  # the only ufunc that lists its loops of times
    wanted = {t for t in theirs.types if not set(t) & set("gGOpPqQ" + times)}
    assert {t for t in ours.types if not set(t) & set("pPqQ")} == wanted
    assert ours.ntypes == len(ours.types) and pickle.loads(pickle.dumps(ours)) is ours
    assert list(inspect.signature(ours).parameters)[-4:] == list(inspect.signature(theirs).parameters)[-4:]


@pytest.mark.parametrize("code", [
    "xp.floor(xp.array([2, -3]))", "xp.trunc(True)", "xp.ceil(xp.array([1], 'u1'))", "xp.rint(xp.array([2, 3], 'i2'))",
    "xp.isnan(xp.array([1, 2]))", "xp.isfinite(3)", "xp.isinf(xp.array([True]))", "xp.absolute(xp.array([True, False]))",
    "xp.sign(xp.array([3 + 4j, 0, complex('inf'), complex('nan')]))", "xp.rint(xp.array([1.5 + 2.5j]))",
    "xp.bitwise_count(xp.array([True]))", "xp.reciprocal(xp.array([1, -1, 2, -2, 7]))",
    "xp.subtract(xp.array([True]), xp.array([True]), dtype='i')", "xp.subtract(xp.array([True]), xp.array([True]))",
    "xp.add(xp.array([1.5]), 1, dtype='i')", "xp.sin(xp.array([1j]), dtype='d')",
    "xp.power.outer(xp.array([2]), xp.array([-1]))", "xp.hypot.reduce([-3.0])", "xp.gcd.reduce([-4])",
    "xp.bitwise_or.reduce(xp.array([1.5, 2.0]), dtype='i')",
    "a = xp.zeros(1, 'i8'); xp.subtract.reduce(xp.array([2.5, 1.0]), out=a, keepdims=True)",
    "a = xp.zeros((), 'i4'); xp.equal.reduce(xp.array([True, False]), out=a)",
    "a = xp.array([5, 6]); xp.floor.at(a, [0, 0])", "a = xp.array([1.5, 4]); xp.subtract.at(a, ([0, 0],), [1, 2])",
    "a = xp.array([[1, 2], [3, 4]]); xp.multiply.at(a, (slice(None), [0, 0]), 3)",
])
def test_loops_and_errors(code):
    check(code)


def test_reciprocal_of_integer_zero():
    with pytest.warns(RuntimeWarning, match="divide by zero encountered in reciprocal"):
        assert nr.reciprocal(nr.array([0], "i4")).tolist() == [-2**31]


def test_at_on_foreign_memory():
    n = np.zeros(3)
    nr.add.at(n, [0, 0, 2], 1)
    assert n.tolist() == [2, 0, 1]
    with pytest.raises(TypeError, match="first operand must be array"):
        nr.add.at([1, 2], 0, 1)
    n.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        nr.add.at(n, 0, 1)


@pytest.mark.parametrize("code", [
    "a = xp.zeros((2, 2)); xp.matmul(xp.ones((2, 2)), xp.ones((2, 2)), out=a)",
    "a = xp.zeros((2, 3)); xp.matmul(xp.ones((2, 2)), xp.ones((2, 2)), out=a)",
    "a = xp.zeros((2, 2), 'i8'); xp.matmul(xp.ones((2, 2)), xp.ones((2, 2)), out=a)",
    "xp.matmul(xp.ones((2, 2)), xp.ones((2, 2)), dtype='f4')", "xp.matmul(1, 2)", "xp.matmul(xp.ones(2), xp.ones(3))",
    "xp.matmul(xp.arange(12).reshape(2, 2, 3), xp.arange(6).reshape(3, 2), axes=[(0, 2), (0, 1), (1, 2)])",
    "xp.vecdot(xp.arange(6).reshape(2, 3), xp.arange(2), axis=0)", "xp.vecdot([[1, 2]], [3, 4], keepdims=True)",
    "xp.vecdot([1j, 2], [3j, 4])", "xp.matvec(xp.ones((2, 3)), xp.arange(3))", "xp.vecmat([1j, 1], xp.ones((2, 3)))",
    "xp.matvec(xp.ones((2, 3)), xp.arange(3), keepdims=True)", "xp.matvec(xp.ones((2, 3)), xp.arange(3), axis=0)",
    "xp.matmul.reduce(xp.ones((2, 2)))", "xp.matmul.outer([1], [2])", "xp.matmul.at(xp.ones(2), 0, 1)",
    "xp.divmod([7, -7], 3)", "xp.divmod(7.5, 2)", "xp.divmod(xp.array([7, 8], 'i4'), 3, dtype='f8')",
    "a = (xp.zeros(2), xp.zeros(2)); xp.divmod([7, -7], 3, out=a)", "xp.divmod([1], 2, out=xp.zeros(1))",
    "a = (xp.ones(2, 'i8'), xp.ones(2, 'i8')); xp.divmod([7, 8], [3, 0], out=a, where=[True, False])",
    "xp.divmod.outer([7, 8], [2, 3])", "xp.divmod.reduce([1, 2])", "xp.divmod.at(xp.ones(2, int), 0, 1)",
    "xp.divmod(1j, 2)", "xp.frexp(xp.array([1.5, 4], 'f4'))", "xp.frexp.reduce([1.0])", "xp.modf([1.5, -2.25])",
    "a = (xp.zeros(1), xp.zeros(1)); xp.modf([1.5], out=a)", "xp.ldexp(xp.array([1.0], 'f4'), xp.array([3], 'i4'))",
    "xp.ldexp([1.0], 2, dtype='f4')", "xp.ldexp(1.0, xp.array([2], 'u8'))",
])
def test_mixed_and_generalized(code):
    check(code)


def test_resolve_dtypes():
    i4, f4, f8 = (nr.dtype(c) for c in ("i4", "f4", "f8"))
    assert nr.add.resolve_dtypes((i4, f4, None)) == (f8, f8, f8)
    assert nr.add.resolve_dtypes((i4, int, None)) == (i4, i4, i4)
    assert nr.add.resolve_dtypes((None, i4, None), reduction=True) == (nr.dtype("i8"),) * 3
    with pytest.raises(TypeError, match="Cannot cast"):
        nr.add.resolve_dtypes((f8, f8, i4))
