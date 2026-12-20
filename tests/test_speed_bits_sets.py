"""shares_memory, isin, packbits, unpackbits and linalg.matrix_norm, which take faster paths since
1.0.0, give what NumPy gives: views of every shape and stride, dtypes, NaN and signed zeros, bit orders,
axes and counts, lengths on each side of the cuts where threads start."""

import itertools

import numers as nr
import pytest
from test_tricks import same

np = pytest.importorskip("numpy")

R = np.random.default_rng(5)


def views(xp, base):
    """Many views of one buffer: slices, steps both ways, transposes, reshapes and dtype views."""
    a = base
    m = base[:240].reshape(12, 20)
    return [a, a[::2], a[1::2], a[::-3], a[5:50], a[7:8], a[:0], m, m.T, m[::3, 1::4], m[:, ::-2],
            m[2:5], a[3:243].reshape(4, 6, 10)[:, ::2, 1::3], a.view(xp.int32)[1::3], a.view(xp.uint8)[13:400:7]]


def test_shares_memory_all_pairs():
    ours, theirs = views(nr, nr.zeros(600)), views(np, np.zeros(600))
    for (x, y), (p, q) in zip(itertools.product(ours, repeat=2), itertools.product(theirs, repeat=2)):
        assert nr.shares_memory(x, y) == np.shares_memory(p, q), (p.shape, p.strides, q.shape, q.strides)
        assert nr.may_share_memory(x, y) == np.may_share_memory(p, q)


def test_shares_memory_hard_interleavings():
    for n in (10, 1_000, 2_000_001):
        a, b = nr.zeros(n), np.zeros(n)
        for f in (lambda x: (x[::2], x[1::2]), lambda x: (x[::3], x[1::3]), lambda x: (x[::6], x[3::4]),
                  lambda x: (x[::2], x[::3]), lambda x: (x[1:].view(nr.uint8 if x is a else np.uint8)[::16], x[::2])):
            assert nr.shares_memory(*f(a)) == np.shares_memory(*f(b))


ISIN_DTYPES = ["bool", "int8", "uint8", "int16", "uint32", "int64", "uint64", "float32", "float64"]


@pytest.mark.parametrize("dtype", ISIN_DTYPES)
@pytest.mark.parametrize("n", [0, 1, 50, 300_000])
def test_isin_matches(dtype, n):
    if dtype == "bool":
        a, t = R.random(n) < 0.5, R.random(max(n // 3, 1)) < 0.2
    elif np.dtype(dtype).kind in "iu":
        info = np.iinfo(dtype)
        a = R.integers(info.min, info.max, n, dtype=dtype, endpoint=True)
        a[::2] = R.integers(0, 50, len(a[::2]))
        t = np.concatenate([R.integers(0, 60, 40), [info.max, info.min]]).astype(dtype)
    else:
        a = np.round(R.standard_normal(n) * 10).astype(dtype)
        a[::5] = np.nan
        a[1::7] = -0.0
        t = np.array([0.0, 1.0, -3.0, np.nan, np.inf, 7.0], dtype=dtype)
    for invert, unique in itertools.product([False, True], repeat=2):
        # With assume_unique, NumPy's answer is defined for unique inputs only.
        x, y = (np.unique(a), np.unique(t)) if unique else (a, t)
        same(nr.isin(nr.asarray(x), nr.asarray(y), invert=invert, assume_unique=unique),
             np.isin(x, y, invert=invert, assume_unique=unique))
    same(nr.isin(nr.asarray(a)[::-2], nr.asarray(t)[::2]), np.isin(a[::-2], t[::2]))


def test_isin_wide_ranges_and_mixed_dtypes():
    a = np.array([0, 2**62, -2**62, 5, 2**63 - 1, -1], dtype=np.int64)
    t = np.array([2**62, -1, 2**63 - 1], dtype=np.int64)
    same(nr.isin(nr.asarray(a), nr.asarray(t)), np.isin(a, t))
    u = np.array([0, 2**64 - 1, 7], dtype=np.uint64)
    same(nr.isin(nr.asarray(u), nr.asarray(u[1:])), np.isin(u, u[1:]))
    i, f = np.arange(-5, 5, dtype=np.int16), np.array([1.0, 2.5, -3.0])
    same(nr.isin(nr.asarray(i), nr.asarray(f)), np.isin(i, f))
    same(nr.isin(nr.asarray(i), nr.asarray(i[::3]), kind="table"), np.isin(i, i[::3], kind="table"))
    m = np.arange(24, dtype=np.int32).reshape(2, 3, 4).transpose(2, 0, 1)
    out = nr.isin(nr.asarray(m), nr.asarray([3, 5, 7]))
    same(out, np.isin(m, [3, 5, 7]))
    assert out.flags.c_contiguous


@pytest.mark.parametrize("n", [0, 1, 7, 8, 9, 63, 4097, 300_001, 2_400_017])
def test_packbits_matches(n):
    m = R.random(n) < 0.5
    raw = R.integers(0, 4, n, dtype=np.uint8)
    for order in ("big", "little"):
        same(nr.packbits(nr.asarray(m), bitorder=order), np.packbits(m, bitorder=order))
        same(nr.packbits(nr.asarray(raw), bitorder=order), np.packbits(raw, bitorder=order))
        # booleans that hold other bytes than 0 and 1
        same(nr.packbits(nr.asarray(raw).view(nr.bool_), bitorder=order), np.packbits(raw.view(bool), bitorder=order))


@pytest.mark.parametrize("shape", [(3, 17), (5, 1), (4, 3, 9), (40_000, 13), (2, 0)])
def test_packbits_axes(shape):
    m = R.random(shape) < 0.5
    for axis in [None, *range(-len(shape), len(shape))]:
        for order in ("big", "little"):
            same(nr.packbits(nr.asarray(m), axis=axis, bitorder=order), np.packbits(m, axis=axis, bitorder=order))
    same(nr.packbits(nr.asarray(m)[:, ::2], axis=-1), np.packbits(m[:, ::2], axis=-1))


@pytest.mark.parametrize("n", [0, 1, 3, 1001, 300_001, 1_000_003])
def test_unpackbits_matches(n):
    u = R.integers(0, 256, n, dtype=np.uint8)
    for order in ("big", "little"):
        # NumPy leaves the bytes past the input unset when there is no input at all.
        for count in (None, 0) if n == 0 else (None, 0, 5, -3, 8 * n, 8 * n + 11):
            same(nr.unpackbits(nr.asarray(u), count=count, bitorder=order),
                 np.unpackbits(u, count=count, bitorder=order))


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 5), (70_000, 3)])
def test_unpackbits_axes(shape):
    u = R.integers(0, 256, shape, dtype=np.uint8)
    for axis in [None, *range(-len(shape), len(shape))]:
        for count in (None, 3, 13):
            for order in ("big", "little"):
                same(nr.unpackbits(nr.asarray(u), axis=axis, count=count, bitorder=order),
                     np.unpackbits(u, axis=axis, count=count, bitorder=order))


@pytest.mark.parametrize("dtype", ["float64", "float32", "int32", "complex128", "bool"])
@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (4, 5, 6), (2, 0, 3), (300, 300)])
def test_matrix_norm_fro(dtype, shape):
    x = (R.standard_normal(shape) * 3).astype(dtype)
    for keepdims in (False, True):
        ours = nr.linalg.matrix_norm(nr.asarray(x), keepdims=keepdims)
        theirs = np.linalg.matrix_norm(x, keepdims=keepdims)
        assert (ours.shape, ours.dtype.name) == (theirs.shape, theirs.dtype.name)
        np.testing.assert_allclose(np.asarray(ours), theirs, rtol=1e-6 if dtype == "float32" else 1e-13)
    t = np.ascontiguousarray(np.swapaxes(x, -1, -2))
    np.testing.assert_allclose(np.asarray(nr.linalg.matrix_norm(nr.asarray(t).mT)), np.linalg.matrix_norm(t.mT),
                               rtol=1e-6 if dtype == "float32" else 1e-13)


def test_matrix_norm_fro_specials():
    for v in ([[np.nan, 1.0]], [[np.inf, 1.0]], [[1e200, 1e200]], [[1e-200, 0.0]], [[0.0, 0.0]]):
        x = np.array(v)
        same(nr.linalg.matrix_norm(nr.asarray(x)), np.linalg.matrix_norm(x))
