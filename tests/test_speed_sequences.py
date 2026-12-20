"""A list of arrays becomes an array with one cast per array, iterating a 1-d array reads its elements
directly, and ``ndenumerate`` reads through ``a.flat``, since 1.0.0; ``piecewise`` gains from the first.
The results are NumPy's."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.filterwarnings("ignore:Casting complex values")

DTYPES = ["?", "i1", "u1", "i2", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16"]


def sample(shape, dtype):
    x = (np.arange(int(np.prod(shape))) % 17 - 5).reshape(shape)
    if dtype == "?":
        return x > 0
    if dtype[0] == "u":
        return np.abs(x).astype(dtype)
    return x.astype(dtype)


@pytest.mark.parametrize("a", DTYPES)
@pytest.mark.parametrize("b", ["?", "i1", "u8", "f4", "f8", "c8"])
def test_list_of_arrays_promotes_as_numpy(a, b):
    x, y = sample((3, 4), a), sample((3, 4), b)
    for d in [None, bool, "i4", "f8", "c16"]:
        want = np.asarray([x, y, x], dtype=d)
        ours = np.asarray(nr.asarray([nr.asarray(x), nr.asarray(y), nr.asarray(x)], dtype=d))
        assert ours.dtype == want.dtype and ours.shape == want.shape
        np.testing.assert_array_equal(ours, want)


def test_list_of_arrays_shapes_and_mixtures():
    x = np.arange(6.0).reshape(2, 3)
    cases = [
        [x, x[::-1]],
        (x.T, x.T),
        [np.float64(1.0) * x[0, 0], x[0, 1]],
        [x[0], [1.0, 2.0, 3.0]],
        [x[0], x[1], 4.0],
        [np.arange(3), np.arange(3.0)[::-1]],
        [x[:, ::2], x[:, 1:]],
        [np.array(2.5), np.array(3)],
    ]
    for case in cases:
        ours_in = [nr.asarray(c) if isinstance(c, np.ndarray) else c for c in case]
        ours_in = type(case)(ours_in)
        try:
            want = np.asarray(case)
        except ValueError as e:
            with pytest.raises(ValueError):
                nr.asarray(ours_in)
            continue
        ours = np.asarray(nr.asarray(ours_in))
        assert ours.dtype == want.dtype and ours.shape == want.shape
        np.testing.assert_array_equal(ours, want)
    with pytest.raises(ValueError):
        nr.asarray([nr.arange(3), nr.arange(4)])
    deep = nr.zeros((1,) * 62)
    assert nr.asarray([deep, deep]).shape == (2,) + (1,) * 62
    assert nr.asarray([[deep]]).ndim == 64
    times = [nr.asarray(np.array(["2020-01-01"], "M8[D]"))] * 2
    assert nr.asarray(times).dtype == np.dtype("M8[D]")


def test_iteration_of_one_axis():
    for d in DTYPES + ["M8[s]", "m8[ms]"]:
        w = sample((7,), d if d[0] not in "Mm" else "i8")
        if d[0] in "Mm":
            w = w.astype("i8").astype(d)
        ours = list(nr.asarray(w))
        want = list(w)
        assert len(ours) == len(want)
        for o, x in zip(ours, want):
            assert type(o).__name__ == type(x).__name__
            assert np.asarray(o).tobytes() == np.asarray(x).tobytes()
    v = nr.arange(10.0)[::-3]
    assert [float(e) for e in v] == [9.0, 6.0, 3.0, 0.0]
    s = nr.asarray(["ab", "c"])
    assert list(s) == ["ab", "c"]
    rows = list(nr.arange(6).reshape(2, 3))
    assert [r.tolist() for r in rows] == [[0, 1, 2], [3, 4, 5]]
    with pytest.raises(TypeError):
        iter(nr.asarray(1.0))


@pytest.mark.parametrize("shape", [(), (0,), (5,), (3, 4), (2, 0, 3), (2, 3, 4)])
def test_ndenumerate(shape):
    w = np.arange(int(np.prod(shape)), dtype="f4").reshape(shape)
    for x in (w, w.T, w[..., ::-1] if w.ndim else w):
        ours = list(nr.ndenumerate(nr.asarray(x)))
        want = list(np.ndenumerate(x))
        assert [i for i, _ in ours] == [i for i, _ in want]
        assert [type(v).__name__ for _, v in ours] == [type(v).__name__ for _, v in want]
        assert [float(v) for _, v in ours] == [float(v) for _, v in want]


def test_ndenumerate_reads_lazily():
    a = nr.arange(4.0)
    it = nr.ndenumerate(a)
    assert next(it) == ((0,), 0.0)
    a[1] = 9.0
    assert next(it) == ((1,), 9.0)
    assert list(nr.ndenumerate([[1, 2], [3, 4]])) == list(np.ndenumerate([[1, 2], [3, 4]]))


def test_piecewise():
    x = np.linspace(-2, 2, 101)
    a = nr.asarray(x)
    cases = [
        ([x < 0, x >= 0], [lambda t: -t, lambda t: t]),
        ([x < -1, (x >= -1) & (x < 1)], [-1.0, lambda t: t * 2, 5.0]),
        ([x > 10], [1.0, 0.0]),
        (x < 0, [lambda t: t ** 2, 3.0]),
    ]
    for conds, funcs in cases:
        want = np.piecewise(x, conds, funcs)
        ours_conds = [nr.asarray(c) for c in conds] if isinstance(conds, list) else nr.asarray(conds)
        ours = np.asarray(nr.piecewise(a, ours_conds, funcs))
        np.testing.assert_allclose(ours, want)
        assert ours.dtype == want.dtype
