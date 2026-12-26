"""What `empty` leaves in its elements must not show in anything that is filled afterwards."""

import platform

import numers as nr
import pytest

np = pytest.importorskip("numpy")

SIZES = [1, 7, 100, 5000, 100_000]
DTYPES = ["?", "u1", "i4", "f8", "f2", "c16", ">f8", "S5", "U5", "V6", "M8[s]", "m8[D]", "i4,f8"]


def dirty(n):
    """Frees memory full of ones, for the next array of this size to find."""
    for _ in range(4):
        nr.full(n, 0xFF, "u1")
        x = nr.empty(n, "u1")
        x[:] = 0xFF
        del x


def same(got, expected):
    got, expected = np.asarray(got), np.asarray(expected)
    assert (got.dtype, got.shape) == (expected.dtype, expected.shape)
    assert got.tobytes() == expected.tobytes()


@pytest.mark.parametrize("dtype", DTYPES)
def test_shape_and_memory(dtype):
    for shape in [0, (), 5, (3, 4), (2, 0, 3), (100, 300)]:
        for order in "CF":
            x, a = nr.empty(shape, dtype, order), np.empty(shape, dtype, order)
            assert (x.dtype, x.shape, x.strides) == (a.dtype, a.shape, a.strides)
            assert x.flags.writeable
            assert x.flags.owndata
            x[...] = np.zeros((), dtype)
            same(x, np.zeros(shape, dtype))
    t = nr.zeros((3, 4), "f4", "F")
    for order in "CFAK":
        assert (
            nr.empty_like(t, dtype, order).strides == np.empty_like(np.zeros((3, 4), "f4", "F"), dtype, order).strides
        )


@pytest.mark.parametrize("dtype", ["f8", "i8", "?", "S8", "M8[s]"])
@pytest.mark.parametrize("like", [False, True])
def test_not_zeroed(dtype, like):
    """The point of it: the memory is taken as it is."""
    found, like_that = 0, nr.zeros(5000, dtype)
    for _ in range(50):
        dirty(like_that.nbytes)
        x = nr.empty_like(like_that) if like else nr.empty(5000, dtype)
        found += any(x.tobytes())
        del x
    if platform.libc_ver()[0] != "glibc":
        pytest.skip("another allocator may hand out zeros")
    assert found


def test_reads_settle():
    """An element keeps the value that was read from it."""
    for n in SIZES:
        dirty(8 * n)
        x = nr.empty(n)
        first = x.tobytes()
        assert all(x.tobytes() == first for _ in range(5))
        assert x.copy().tobytes() == first


@pytest.mark.parametrize("dtype", ["U5", "i4,U3", "T"])
def test_text_and_records_are_zeros(dtype):
    for n in SIZES[:4]:
        dirty(nr.empty(n, dtype).nbytes)
        assert nr.empty(n, dtype).tolist() == nr.zeros(n, dtype).tolist() == np.zeros(n, dtype).tolist()


@pytest.mark.parametrize("n", SIZES)
def test_nothing_shows_through(n):
    r = np.random.default_rng(n)
    a, m, words = r.normal(size=n), r.random(n) < 0.5, np.array(["a", "bcd", "", "x"])[r.integers(0, 4, n)]
    i = r.integers(0, n, n)
    for of in [
        lambda L, a, m, w, i: L.zeros(n),
        lambda L, a, m, w, i: L.zeros_like(a),
        lambda L, a, m, w, i: L.zeros_like(a, "V6"),
        lambda L, a, m, w, i: L.ones_like(a),
        lambda L, a, m, w, i: L.ones_like(a, "S5"),
        lambda L, a, m, w, i: L.full(n, "ab", "S5"),
        lambda L, a, m, w, i: L.full(n, b"ab", "V6"),
        lambda L, a, m, w, i: L.full(n, 5, "M8[s]"),
        lambda L, a, m, w, i: L.full(n, 2.5, ">f8"),
        lambda L, a, m, w, i: L.full_like(a, 3),
        lambda L, a, m, w, i: L.full_like(a, 3, "c16"),
        lambda L, a, m, w, i: L.full_like(a, b"x", "S4"),
        lambda L, a, m, w, i: w.astype("S6"),
        lambda L, a, m, w, i: w.astype("S6").astype("S9"),
        lambda L, a, m, w, i: w.astype("S6").astype("V9"),
        lambda L, a, m, w, i: a.astype("S20"),
        lambda L, a, m, w, i: a[m],
        lambda L, a, m, w, i: w.astype("S6")[m],
        lambda L, a, m, w, i: L.compress(m, L.stack((a, a)), axis=1),
        lambda L, a, m, w, i: L.choose(m, [a, -a]),
        lambda L, a, m, w, i: L.pad(a, 3),
        lambda L, a, m, w, i: L.tril(L.outer(a[:60], a[:60])),
        lambda L, a, m, w, i: L.diag(a[:60]),
        lambda L, a, m, w, i: L.bincount(i),
        lambda L, a, m, w, i: L.where(m, a, 0),
        lambda L, a, m, w, i: L.resize(a, n + 9),
        lambda L, a, m, w, i: L.insert(a, 0, 5),
        lambda L, a, m, w, i: L.histogram(a, 10)[0],
        lambda L, a, m, w, i: L.concatenate((w.astype("S2"), w.astype("S6"))),
        lambda L, a, m, w, i: L.strings.ljust(w.astype("S6"), 9),
        lambda L, a, m, w, i: L.lib.stride_tricks.as_strided(a[:0], (0, 3), (8, 8)).copy(),
    ]:
        dirty(8 * n)
        same(of(nr, *map(nr.asarray, (a, m, words, i))), of(np, a, m, words, i))


def test_numbers_out_of_any_bytes():
    """Bools with bytes that are neither 0 nor 1 count as true, wherever they come from."""
    r = np.random.default_rng(1)
    for n in SIZES:
        raw = (r.integers(0, 256, n) * (r.random(n) < 0.6)).astype("u1").tobytes()
        m, x = np.frombuffer(raw, "?"), nr.frombuffer(raw, "?")
        a = r.normal(size=n)
        y = nr.asarray(a)
        assert nr.count_nonzero(x) == np.count_nonzero(m) == x.sum()
        same(y[x], a[m])
        same(nr.nonzero(x)[0], np.nonzero(m)[0])
        same(nr.where(x, y, -y), np.where(m, a, -a))
        same(nr.compress(x, y), np.compress(m, a))
        assert x.tolist() == m.tolist()
