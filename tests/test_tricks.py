"""r_/c_/mgrid/s_, flat, in-place resize, bincount, block, piecewise and broadcast, compared with NumPy."""

import subprocess
import sys
import warnings

import pytest

import numers as nr

np = pytest.importorskip("numpy")


def same(ours, theirs):
    """The same nesting, shapes, dtypes and values."""
    if isinstance(theirs, (tuple, list)):
        assert type(ours) is type(theirs) and len(ours) == len(theirs)
        for a, b in zip(ours, theirs):
            same(a, b)
    elif isinstance(theirs, (np.ndarray, np.generic)):
        assert isinstance(ours, nr.Array) == isinstance(theirs, np.ndarray)
        assert (ours.shape, ours.dtype.name) == (theirs.shape, theirs.dtype.name)
        np.testing.assert_array_equal(np.asarray(ours), theirs)
    else:
        assert ours == theirs


def check(code, text=True, **names):
    """``code`` gives the same with numers and numpy as ``xp``: the result, or the error (and its ``text``)."""
    def run(xp):
        space = {"xp": xp, **{k: v(xp) for k, v in names.items()}}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                if ";" in code:
                    exec(code, space)
                    return space["a"]
                return eval(code, space)
        except Exception as e:
            return e
    ours, theirs = run(nr), run(np)
    if isinstance(theirs, Exception) or isinstance(ours, Exception):
        # numers raises its own AxisError, and the TypeError that NumPy's ufunc errors are.
        assert type(ours).__name__ == type(theirs).__name__ or isinstance(theirs, type(ours)), (ours, theirs)
        assert not text or str(ours).replace("numers", "numpy") == str(theirs)
    else:
        same(ours, theirs)


def test_without_numpy():
    code = ("import sys; sys.modules['numpy'] = None; import numers as nr; a = nr.arange(6).reshape(2, 3); "
            "a.T.flat[1:3] = [7, 8]; assert a.tolist() == [[0, 8, 2], [7, 4, 5]]; "
            "assert nr.r_[a.flat, 1].shape == (7,) and nr.mgrid[:2, :3].shape == (2, 2, 3)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_names():
    assert nr.int_ is nr.intp and nr.uint is nr.uintp
    assert nr.bool(1) is nr.True_ and nr.array([0, 1]).astype(bool)[0] is nr.False_
    assert (nr.array([1, 2]) == nr.array([1, 3]))[0] is nr.True_


GRIDS = ["0:5", "-1:1:5j", "1.5:4", "0:1:1j", "0:4,0:5", "0:4,", "0:1:3j,0:2", "1:7:2,0:1:.25,3:0:-1", ":3,:2"]


@pytest.mark.parametrize("key", GRIDS)
@pytest.mark.parametrize("grid", ["mgrid", "ogrid"])
def test_grids(grid, key):
    check(f"xp.{grid}[{key}]")


@pytest.mark.parametrize("code", [
    "xp.r_[1:4, 0, 4]", "xp.r_[-1:1:6j, [0]*3, 5, 6]", "xp.r_[xp.array([1, 2]), 0., xp.array([4])]",
    "xp.r_['-1', A, A]", "xp.r_['0,2', [1, 2], [3, 4]]", "xp.r_['0,2,0', [1, 2, 3], [4, 5, 6]]",
    "xp.r_['1,2,0', [1, 2, 3], [4, 5, 6]]", "xp.r_['0,3,1', [1, 2], [[3, 4]]]", "xp.r_['0,2', :3, 3:6]",
    "xp.r_['1,3,0', :3]", "xp.r_[xp.array([1], 'f4'), 1.5]", "xp.r_[xp.array([1], 'i1'), 3]", "xp.r_[True, 2]",
    "xp.c_[xp.array([1, 2, 3]), xp.array([4, 5, 6])]", "xp.c_[A, [7, 8]]", "xp.c_[1:3, 3:5]", "xp.r_['x', 1]",
    "xp.r_['1,x', 1]", "xp.r_[1, 'r']", "len(xp.r_)", "xp.s_[1:2, ...]", "xp.s_[0]", "xp.index_exp[0]", "xp.index_exp[::2, 1]"])
def test_concatenators(code):
    check(code, A=lambda xp: xp.array([[1, 2], [3, 4]]))


FLAT_KEYS = ["3", "-1", "12", "-13", "1:5", "::-1", "20:", "...", "()", "[1, 2]", "[[1, 2], [3, 4]]", "[]", "None", "1.5",
             "1, 2", "(1,)", "True", "False", "xp.True_", "xp.array(3)", "xp.array([True] * 12)", "xp.array([True] * 11)",
             "a > 5", "[1., 2.]", "[15]", "[-13]", "'a'", "[True, False]", "[True, 1]", "xp.array([1, 2], 'i2')",
             "xp.uint8(1)", "xp.array([1, 2]).flat"]
ARRAYS = {"c": lambda xp: xp.arange(12.).reshape(3, 4), "f": lambda xp: xp.arange(12).reshape(4, 3).T,
          "step": lambda xp: xp.arange(24).reshape(3, 8)[:, ::2]}


@pytest.mark.parametrize("array", ARRAYS)
@pytest.mark.parametrize("key", FLAT_KEYS)
def test_flat_indexing(array, key):
    check(f"a.flat[{key}]", a=ARRAYS[array])
    for value in ("9", "[7, 8]", "[5]"):
        if key != "True" or value == "9":  # NumPy's deprecated path has other errors for the lists
            check(f"a.flat[{key}] = {value};", a=ARRAYS[array])


@pytest.mark.parametrize("code", [
    "a.flat = [1, 2, 3];", "a.flat = 5;", "a.flat = [];", "a.flat[:] = [];", "a.flat[0] = [];",
    "a.flat = xp.arange(24).reshape(2, 12);", "del a.flat[0];", "a.flags.writeable = False; a.flat[0] = 1",
    "a.flat[1:3] = [1.5, 2.5];", "len(a.flat)", "a.flat < 3", "a.flat == a.flat", "a.flat.copy()",
    "list(a.flat)", "[xp.sum(a.flat), xp.sort(a.flat)]", "xp.array(a.flat)", "a.flat.index", "a.flat.coords"])
@pytest.mark.parametrize("array", ARRAYS)
def test_flat(array, code):
    check(code, a=ARRAYS[array])


def test_flat_assignment_reads_first():
    a = nr.arange(6).reshape(3, 2)
    a.flat = a[::-1]  # NumPy reads elements it has already overwritten
    assert a.tolist() == [[4, 5], [2, 3], [0, 1]]
    with pytest.raises(AttributeError):
        del a.flat
    with pytest.raises(TypeError):
        a.flat = None


def test_flat_iterator():
    a = nr.arange(6).reshape(2, 3)
    it, theirs = a.flat, np.arange(6).reshape(2, 3).flat
    assert it.base is a and iter(it) is it and type(it).__name__ == "flatiter"
    for x, y in zip(it, theirs, strict=True):
        assert x == y and it.index == theirs.index
        if it.index < 6:
            assert it.coords == theirs.coords
    with pytest.raises(AttributeError):
        it.index = 1
    c, f = a.flat.__array__(), a.T.flat.__array__()
    assert c.flags.writeable and not f.flags.writeable and nr.array(f).tolist() == [0, 3, 1, 4, 2, 5]
    c[0] = 9
    assert a[0, 0] == 9


RESIZES = [
    "x.resize((5, 5))", "x.resize(2, 2)", "x.resize(None)", "x.resize()", "x.resize(-1)", "x.resize((-1, 3))",
    "y = x; x.resize(2)", "y = x; x.resize(2, refcheck=False)", "y = x[:]; y.resize(2)", "y = x[:]; x.resize(2)",
    "m = memoryview(x); x.resize(2)", "x = x[::2]; x.resize(2)", "y = x[:]; y.resize(9); x = y", "y = x[:]; x.resize(9)",
    "x = xp.array([[0, 1], [2, 3]], order='F'); x.resize((2, 1))", "x = xp.array([[0, 1], [2, 3]], order='F'); x.resize((3, 3))",
    "x.flags.writeable = False; x.resize(2)", "x.resize(())", "x.resize((0, 3))", "x = xp.zeros((0, 3)); x.resize(2, 2)"]


@pytest.mark.parametrize("code", RESIZES)
def test_resize(code):
    def run(xp):
        space = {"xp": xp}
        exec(f"def f():\n    x = xp.eye(3)\n    {code}\n    return x", space)
        try:
            return space["f"]()
        except Exception as e:
            return e
    ours, theirs = run(nr), run(np)
    if isinstance(theirs, Exception):
        assert type(ours) is type(theirs) and str(ours) == str(theirs)
    else:
        same(ours, theirs)
        assert ours.flags.writeable == theirs.flags.writeable
        assert ours.ndim < 2 or ours.flags.f_contiguous == theirs.flags.f_contiguous


def test_resize_arguments():
    for bad in ({"order": 1}, {"refcheck": "hi"}):
        with pytest.raises(TypeError):
            nr.eye(3).resize(2, **bad)
    with pytest.raises(TypeError):
        nr.eye(3).resize("hi")
    a = nr.arange(4)
    view = a[1:]
    a.resize(2, refcheck=False)  # the view keeps the old memory
    assert a.tolist() == [0, 1] and view.tolist() == [1, 2, 3]


@pytest.mark.parametrize("args", [
    "[1, 2, 2]", "[]", "[], minlength=3", "[1, -1]", "[1.5]", "3", "[1, 2], [1]", "[1, 2], minlength=-1",
    "[1, 2], minlength=None", "[1, 2], minlength='a'", "[True, False]", "xp.array([1, 2], 'u8')", "[1, 2], weights=[.5, 1]",
    "[1, 1, 2], [1, 2, 3], 5", "[], []", "xp.array([], float)", "[1, 2], None", "xp.array([3, 0], 'i1')"])
def test_bincount(args):
    check(f"xp.bincount({args})")


@pytest.mark.parametrize("code", [
    "xp.block([[1, 2], [3]])", "xp.block([[1, 2], 3])", "xp.block((1, 2))", "xp.block([])", "xp.block([[], 1])", "xp.block(5)",
    "xp.block([1, []])", "xp.block([[[1]], [[2, (1,)]]])", "xp.block([[1, 2], []])", "xp.block(A)", "xp.block([A, A * 1.5])",
    "xp.block([[A, A], [A, A]])", "xp.block([[A, [[1], [2]]], [5, 6, 7]])", "xp.block([[[A]], [[A]]])", "xp.block([1, A[0]])"])
def test_block(code):
    if code == "xp.block([[1, 2], [3]])":  # NumPy's text names the axis; the type is what counts here
        with pytest.raises(ValueError):
            nr.block([[1, 2], [3]])
        return
    check(code, A=lambda xp: xp.array([[1, 2], [3, 4]]))


def test_block_order():
    a = nr.ones((3, 2, 4), order="F")
    assert nr.block([[[a, a]]]).flags.f_contiguous and nr.block([[[a, a.copy("C")]]]).flags.c_contiguous
    b = nr.eye(2)
    assert nr.block(b) is not b and nr.block([b]).flags.owndata
    nr.block([b])[0, 0] = 5
    assert b[0, 0] == 1


@pytest.mark.parametrize("code", [
    "xp.piecewise([0, 0], [True, False], [1])", "xp.piecewise([0, 0], [[True, False]], [1])",
    "xp.piecewise([0, 0], xp.array([True, False]), [1])", "xp.piecewise([0, 0], [[False, True]], [lambda x: -1])",
    "xp.piecewise([1., 2], [[True, False], [False, True]], [3, 4])", "xp.piecewise([1, 2], [[True, False]], [1, 2, 3])",
    "xp.piecewise(3, [True, False], [4, 0])", "xp.piecewise(3, True, [4, 0])", "xp.piecewise(3, [False, False], [1, 2, 9])",
    "xp.piecewise(xp.linspace(-2, 2, 5), [xp.arange(5) < 2], [lambda x, k: x * k, 7], 3)", "xp.piecewise(5, [], [1])"])
def test_piecewise(code):
    check(code)


@pytest.mark.parametrize("code", [
    "xp.broadcast([1, 2], [[1], [2], [3]]).shape", "xp.broadcast([1, 2], [1, 2, 3])", "xp.broadcast().shape",
    "xp.broadcast([1, 2]).nd", "xp.broadcast(3).size", "list(xp.broadcast([1, 2], [3]))", "xp.broadcast(*[1] * 65)",
    "xp.broadcast(xp.broadcast([1, 2], [3]), [[1], [2]]).numiter", "xp.broadcast_shapes((1, 2), (3, 1))", "xp.broadcast_shapes()",
    "xp.broadcast_shapes(3, (2, 1))", "xp.broadcast_shapes((2,), (3,))", "xp.broadcast_shapes((4, 3), (1, 3), (2, 3))",
    "xp.broadcast_shapes((-1,))", "xp.broadcast_shapes(*[(1, 2)] * 40)", "xp.broadcast_shapes((5, 1), (0,))",
    "xp.broadcast_arrays([1, 2], [1, 2, 3])"])
def test_broadcast(code):
    check(code)


def test_broadcast_iterator():
    b = nr.broadcast([1, 2], [[3], [4]])
    assert next(b) == (1, 3) and b.index == 1
    assert [x.tolist() for x in (i.copy() for i in b.iters)] == [[1, 2, 1, 2], [3, 3, 4, 4]]
    b.reset()
    assert (b.index, len(list(b)), b.index) == (0, 4, 4)


def test_requirements():
    a = nr.arange(6).reshape(2, 3)
    assert nr.require(a) is a and nr.require(a, requirements=["C", "A", "W"]) is a
    f = nr.require(a, "f4", ["f", "O"])
    assert f.flags.f_contiguous and f.flags.owndata and f.dtype == "f4"
    assert nr.require(a[:], requirements="O").flags.owndata
    a.flags.writeable = False
    assert nr.require(a, requirements=["W"]).flags.writeable
    for bad, error in ((["C", "F"], ValueError), (["Q"], KeyError)):
        with pytest.raises(error):
            nr.require(a, None, bad)
    for x in (3, [1, 2], [[1, 2], [3, 4]]):
        ours, theirs = nr.asfortranarray(x), np.asfortranarray(x)
        assert ours.flags.f_contiguous
        same(ours, theirs)


def test_astype():
    a = nr.array([1.5, 2.5])
    assert nr.astype(a, int).tolist() == [1, 2] and nr.astype(a, float, copy=False) is a
    assert nr.astype(a, float) is not a
    with pytest.raises(TypeError):
        nr.astype([1, 2], float)
    with pytest.raises(ValueError, match="Device not understood"):
        nr.astype(a, int, device="gpu")
