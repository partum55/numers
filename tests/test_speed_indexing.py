"""`a[i]`, `a[i, j]` and `a.item(i)` read the element directly, scalars are made without their Python
`__new__`, and `broadcast` makes its iterators when first needed, since 1.0.0; the results are
NumPy's for every dtype, layout and key."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")

NUMBERS = ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16"]
TIMES = ["M8[s]", "M8[D]", "m8[ms]"]


def sample(n, dtype):
    base = np.arange(n) * 7 - 11
    if dtype == "?":
        return base % 3 == 0
    if dtype.startswith("c"):
        return (base + 0.25j * base[::-1]).astype(dtype)
    if dtype[0] in "Mm":
        return base.astype("i8").astype(dtype)
    if dtype[0] == "u":
        return np.abs(base).astype(dtype)
    return base.astype(dtype)


def same_scalar(ours, want):
    assert type(ours).__name__ == type(want).__name__
    assert ours.dtype == want.dtype
    if isinstance(want, np.inexact) and np.isnan(want):
        assert np.isnan(np.asarray(ours))
    else:
        assert np.asarray(ours).tobytes() == np.asarray(want).tobytes()
    assert repr(ours).replace("numers", "np") == repr(want)


@pytest.mark.parametrize("dtype", NUMBERS + TIMES)
def test_one_axis(dtype):
    w = sample(9, dtype)
    a = nr.asarray(w)
    for i in [0, 3, 8, -1, -9]:
        same_scalar(a[i], w[i])
        assert a.item(i) == w.item(i)


@pytest.mark.parametrize("dtype", ["i1", "f8", "c16", "?", "M8[s]"])
@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4), (2, 1, 3, 2)])
def test_many_axes(dtype, shape):
    w = sample(int(np.prod(shape)), dtype).reshape(shape)
    a = nr.asarray(w)
    for flat in [0, 5, int(np.prod(shape)) - 1]:
        key = np.unravel_index(flat, shape)
        key = tuple(int(k) for k in key)
        same_scalar(a[key], w[key])
        neg = tuple(k - n for k, n in zip(key, shape))
        same_scalar(a[neg], w[neg])
        assert a.item(flat) == w.item(flat)
        assert a.item(key) == w.item(key)


def test_five_axes_and_views():
    w = np.arange(2 * 3 * 2 * 2 * 3, dtype="f4").reshape(2, 3, 2, 2, 3)
    a = nr.asarray(w)
    same_scalar(a[1, 2, 0, 1, 2], w[1, 2, 0, 1, 2])
    w2, a2 = w[:, ::-2, 1], a[:, ::-2, 1]
    same_scalar(a2[1, 0, 1, 2], w2[1, 0, 1, 2])
    same_scalar(a2[-1, -1, 0, 0], w2[-1, -1, 0, 0])
    t, wt = a[0, 0, 1].T, w[0, 0, 1].T
    same_scalar(t[2, 1], wt[2, 1])


def test_byte_order():
    w = np.arange(5, dtype=">f8") / 3
    a = nr.asarray(w)
    same_scalar(a[3], w[3])
    w = np.arange(5, dtype=">i4") - 2
    same_scalar(nr.asarray(w)[0], w[0])


def test_special_values():
    w = np.array([np.nan, -0.0, np.inf, -np.inf, 5e-324], dtype="f8")
    a = nr.asarray(w)
    for i in range(5):
        same_scalar(a[i], w[i])
    assert repr(a[1]) == "np.float64(-0.0)".replace("np", "numers")
    big = np.array([2**64 - 1, 2**63], dtype="u8")
    for i in range(2):
        same_scalar(nr.asarray(big)[i], big[i])
    small = np.array([-(2**63), 2**63 - 1], dtype="i8")
    for i in range(2):
        same_scalar(nr.asarray(small)[i], small[i])


def test_scalar_types_behave():
    a = nr.asarray([1.5, 2.5])
    x = a[0]
    assert isinstance(x, float) and isinstance(x, nr.floating) and x == 1.5
    assert hash(x) == hash(1.5)
    z = nr.asarray([1 + 2j])[0]
    assert isinstance(z, complex) and z == 1 + 2j and type(z) is nr.complex128
    i = nr.asarray([3], dtype="i2")[0]
    assert type(i) is nr.int16 and int(i) == 3 and i + 1 == 4
    b = nr.asarray([True])[0]
    assert type(b) is nr.bool and bool(b) is True
    assert b is nr.True_ and nr.asarray([True, False])[1] is nr.False_
    assert nr.zeros((2, 2), bool)[1, 0] is nr.False_ and nr.ones(3, bool).item(0) is True
    h = nr.asarray([1.5], dtype="f2")[0]
    assert type(h) is nr.float16 and float(h) == 1.5
    assert a[1] == nr.float64(2.5) and type(a[1]) is type(nr.float64(2.5))


@pytest.mark.parametrize(
    "key", [10, -11, 2**70, (1,), (1, 2), True, False, 1.0, None, ..., [1], slice(1, 3)]
)
def test_other_keys_one_axis(key):
    w = np.arange(10.0)
    a = nr.asarray(w)
    try:
        want = w[key]
    except Exception as e:
        with pytest.raises(type(e)):
            a[key]
        return
    ours = a[key]
    if isinstance(want, np.ndarray):
        np.testing.assert_array_equal(np.asarray(ours), want)
        assert np.asarray(ours).shape == want.shape
    else:
        same_scalar(ours, want)


def test_out_of_bounds_text():
    a = nr.arange(10.0)
    with pytest.raises(IndexError, match="index 10 is out of bounds for axis 0 with size 10"):
        a[10]
    with pytest.raises(IndexError, match="index -11 is out of bounds for axis 0 with size 10"):
        a[-11]
    c = nr.arange(12.0).reshape(3, 4)
    with pytest.raises(IndexError, match="index 4 is out of bounds for axis 1 with size 4"):
        c[1, 4]
    with pytest.raises(IndexError, match="out of bounds"):
        a.item(10)


@pytest.mark.parametrize("key", [(1,), (1, 2, 0), (1, np.int64(2)), (np.int64(1), 2)])
def test_other_keys_two_axes(key):
    w = np.arange(12.0).reshape(3, 4)
    a = nr.asarray(w)
    try:
        want = w[key]
    except Exception as e:
        with pytest.raises(type(e)):
            a[key]
        return
    ours = a[key]
    if isinstance(want, np.ndarray):
        np.testing.assert_array_equal(np.asarray(ours), want)
    else:
        same_scalar(ours, want)


def test_strings_and_records_unchanged():
    s = nr.asarray(["ab", "cde"])
    assert s[1] == "cde" and type(s[1]).__name__ == "str_"
    r = nr.zeros(2, dtype=[("x", "i4"), ("y", "f8")])
    assert r[0].dtype == np.dtype([("x", "i4"), ("y", "f8")])


def test_flat_iteration():
    w = np.arange(12.0).reshape(3, 4)[:, ::2]
    a = nr.asarray(w)
    for ours, want in zip(list(a.flat), list(w.flat)):
        same_scalar(ours, want)
    same_scalar(a.flat[3], w.flat[3])
    np.testing.assert_array_equal(np.asarray(a.flat[[0, 2]]), w.flat[[0, 2]])


def test_broadcast():
    x, y = np.arange(3.0).reshape(3, 1), np.arange(4)
    b, w = nr.broadcast(nr.asarray(x), nr.asarray(y)), np.broadcast(x, y)
    assert (b.shape, b.nd, b.ndim, b.size, b.numiter, b.index) == (
        w.shape, w.nd, w.ndim, w.size, w.numiter, w.index
    )
    assert len(b.iters) == len(w.iters)
    first = next(b), next(w)
    assert b.index == w.index == 1
    for ours, want in zip(list(b), list(w)):
        assert len(ours) == 2
        same_scalar(ours[0], want[0])
        same_scalar(ours[1], want[1])
    assert first[0] == first[1]
    b.reset()
    assert b.index == 0 and len(list(b)) == 12
    nested = nr.broadcast(nr.broadcast(nr.asarray(x), nr.asarray(y)), 5.0)
    assert nested.numiter == 3 and nested.shape == (3, 4)
    with pytest.raises(ValueError):
        nr.broadcast(nr.arange(3), nr.arange(4))
    assert nr.broadcast([1, 2], [[1], [2]]).shape == (2, 2)


def test_shapes_from_tuples():
    assert nr.broadcast_shapes((3, 1), (4,)) == (3, 4)
    assert nr.broadcast_shapes(3, (2, 1)) == (2, 3)
    assert nr.broadcast_shapes((np.int64(2), 1), [3]) == (2, 3)
    with pytest.raises(ValueError):
        nr.broadcast_shapes((-1, 2))
    with pytest.raises(TypeError):
        nr.broadcast_shapes((1.5, 2))
    assert nr.zeros((np.int64(2), 3)).shape == (2, 3)
    assert nr.arange(6).reshape((np.int32(2), 3)).shape == (2, 3)
    with pytest.raises(ValueError):
        nr.zeros((2, -3))
    with pytest.raises(TypeError):
        nr.zeros((2.0, 3))
    with pytest.raises(TypeError):
        nr.arange(6).reshape((2.0, 3))
