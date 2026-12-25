"""Loops that work in blocks, tiles or on several threads: the same results as NumPy's, bit for bit, on sizes around the edges of the blocks."""

import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

SIZES = [1, 63, 64, 65, 129, 1000]
BIT_GENERATORS = ["PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"]


def same(got, expected):
    got, expected = np.asarray(got), np.asarray(expected)
    assert (got.dtype, got.shape) == (expected.dtype, expected.shape)
    assert got.tobytes() == expected.tobytes()


def events(f, *args):
    """The result, NaN of one kind, and the warnings, but for those of underflow, which numers doesn't give here."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = f(*args)
    out = out if isinstance(out, tuple) else (out,)
    out = [np.asarray(x) for x in out]
    out = [np.where(np.isnan(x), x.dtype.type("nan"), x) if x.dtype.kind == "f" else x for x in out]
    return out, sorted(m for w in seen if "underflow" not in (m := str(w.message)))


SPECIAL = [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 1e-310, -1e-40, 1e300, 2.0**70, 3.5, -7.25]


@pytest.mark.parametrize("name", ["divmod", "floor_divide", "remainder", "fmod"])
@pytest.mark.parametrize("dtype", ["f8", "f4", "f2", "i8", "i4", "u1"])
def test_quotients(name, dtype):
    r = np.random.default_rng(5)
    ours, theirs = getattr(nr, name), getattr(np, name)
    with np.errstate(all="ignore"):
        for n in SIZES:
            for scale in [1.0, 1e3, 1e9, 1e17]:
                if np.dtype(dtype).kind == "f":
                    a = (r.normal(size=n) * scale).astype(dtype)
                    b = r.normal(size=n).astype(dtype)
                else:
                    a, b = (r.integers(0, 120, n).astype(dtype) for _ in range(2))
                pairs = [(a, b), (a, b[:1]), (a[:1], b), (a[::-1], b), (a[::3], b[::3])]
                if np.dtype(dtype).kind == "f":
                    a, b = a.copy(), b.copy()
                    a[r.integers(0, n, 3)] = r.choice(SPECIAL, 3).astype(dtype)
                    b[r.integers(0, n, 3)] = r.choice(SPECIAL, 3).astype(dtype)
                    pairs += [(a, b), (a, a), (np.trunc(b * 100), b[:1])]
                for x, y in pairs:
                    with np.errstate(all="warn"):
                        expected, seen = events(theirs, x, y)
                        got, heard = events(ours, nr.asarray(x), nr.asarray(y))
                    assert seen == heard, (n, scale)
                    for g, e in zip(got, expected, strict=True):
                        same(g, e)


@pytest.mark.parametrize("dtype", ["i8", "i4", "i2", "u8", "f8", "f4"])
@pytest.mark.parametrize("n", [1000, 40_000, 300_000])
def test_sort(n, dtype):
    r = np.random.default_rng(n)
    whole = r.integers(-(2**31), 2**31, n)
    rows = [whole, whole % 7, np.arange(n), np.arange(n)[::-1], np.repeat(whole[:10], n // 10), whole * 2**31]
    if np.dtype(dtype).kind == "f":
        some = r.normal(size=n)
        some[r.integers(0, n, 9)] = [np.nan, np.inf, -np.inf, 0.0, -0.0, -0.0, 0.0, np.nan, 1e30]
        rows.append(some)
    for row in rows:
        row = row.astype(dtype)
        same(nr.sort(nr.asarray(row)) + 0, np.sort(row) + 0)
        unique, count = nr.unique(nr.asarray(row), return_counts=True)
        expected = np.unique(row, return_counts=True)
        same(unique + 0, expected[0] + 0)
        same(count, expected[1])


@pytest.mark.parametrize("dtype", ["f8", "i8", "f4", "i2", "u1", "c16", "S3", "M8[s]"])
@pytest.mark.parametrize("shape", [(1, 5), (3, 4), (33, 100), (317, 129), (5, 7, 9), (2, 64, 65), (600, 500)])
def test_transposed_copies(shape, dtype):
    a = (np.arange(np.prod(shape)) % 251).astype(dtype).reshape(shape)
    x = nr.asarray(a)
    for of in [
        lambda a: a.T.copy(),
        lambda a: a.copy("F"),
        lambda a: a.T.ravel(),
        lambda a: a[::-1, ::2].T.copy(),
        lambda a: a.swapaxes(0, 1).copy(),
    ]:
        same(of(x), of(a))
    assert x.T.tobytes() == a.T.tobytes()
    same(nr.asfortranarray(x), np.asfortranarray(a))
    same(nr.ascontiguousarray(x.T), np.ascontiguousarray(a.T))
    same(nr.column_stack((x, x)), np.column_stack((a, a)))
    same(nr.dstack((x, x)), np.dstack((a, a)))


@pytest.mark.parametrize("index", ["i8", "i4", "u1"])
def test_add_at(index):
    r = np.random.default_rng(3)
    for n in [1, 100, 5000]:
        at = r.integers(0, 100, n).astype(index)
        rows = [at] if index == "u1" else [at, at - 100, np.where(at % 2, at, at - 100).astype(index)]
        for i in rows:
            a, x = np.zeros(100), nr.zeros(100)
            v = r.normal(size=n)
            np.add.at(a, i, v)
            nr.add.at(x, nr.asarray(i), nr.asarray(v))
            same(x, a)
        for bad in [100, -101] if index != "u1" else [100]:
            i = at.copy()
            i[n // 2] = bad
            with pytest.raises(IndexError) as expected:
                np.add.at(np.zeros(100), i, 1.0)
            with pytest.raises(IndexError) as got:
                nr.add.at(nr.zeros(100), nr.asarray(i), 1.0)
            assert str(got.value) == str(expected.value)


@pytest.mark.parametrize("bits", BIT_GENERATORS)
def test_draws(bits):
    """Draws of words in blocks, and what the generator gives after them."""
    ours = nr.random.Generator(getattr(nr.random, bits)(11))
    theirs = np.random.Generator(getattr(np.random, bits)(11))
    draws = [
        lambda g, n: g.integers(0, 100, n),
        lambda g, n: g.integers(-5, 2**31 + 7, n),
        lambda g, n: g.integers(0, 2**32, n),
        lambda g, n: g.integers(0, 2**32 - 1, n),
        lambda g, n: g.integers(3, 4, n),
        lambda g, n: g.integers(0, 2**40, n),
        lambda g, n: g.integers(0, 3 * 2**30, n, dtype="u4"),
        lambda g, n: g.integers(-(2**31), 2**31, n, dtype="i4"),
        lambda g, n: g.integers(0, 9, n, dtype="u1"),
        lambda g, n: g.exponential(2.5, n),
        lambda g, n: g.standard_exponential(n),
        lambda g, n: g.gumbel(1.0, 2.0, n),
        lambda g, n: g.logistic(1.0, 2.0, n),
        lambda g, n: g.laplace(1.0, 2.0, n),
        lambda g, n: g.rayleigh(2.0, n),
        lambda g, n: g.pareto(3.0, n),
        lambda g, n: g.power(3.0, n),
        lambda g, n: g.weibull(3.0, n),
        lambda g, n: g.weibull(0.0, n),
        lambda g, n: g.geometric(0.01, n),
        lambda g, n: g.geometric(0.5, n),
        lambda g, n: g.uniform(-1.0, 3.0, n),
        lambda g, n: g.random(n, dtype="f4"),
    ]
    for n in [0, 1, 2, 255, 256, 257, 511, 513, 3001]:
        for draw in draws:
            same(draw(ours, n), draw(theirs, n))
            same(ours.integers(0, 10), theirs.integers(0, 10))
    ours, theirs = (lib.random.RandomState(5) for lib in (nr, np))
    for n in [1, 255, 257, 3001]:
        for draw in [
            lambda g, n: g.randint(0, 100, n),
            lambda g, n: g.randint(-3, 2**33, n),
            lambda g, n: g.exponential(2.0, n),
            lambda g, n: g.gumbel(size=n),
            lambda g, n: g.logistic(size=n),
        ]:
            same(draw(ours, n), draw(theirs, n))


def test_affixes():
    words = np.array(["", "a", "ab", "aba", "b", "abab", "ab\0", "abcdefgh"])
    for w in [words, words.reshape(2, 4), words[::2], np.tile(words, 40)]:
        x = nr.asarray(w)
        for affix in ["", "a", "ab", "abcdefghi", "h"]:
            for name in ["startswith", "endswith"]:
                ours, theirs = getattr(nr.strings, name), getattr(np.strings, name)
                same(ours(x, affix), theirs(w, affix))
                same(ours(x, [affix]), theirs(w, [affix]))
                same(ours(x, affix, 1), theirs(w, affix, 1))
                same(ours(x, affix, 0, 2), theirs(w, affix, 0, 2))
                same(ours(x, affix, 0, -1), theirs(w, affix, 0, -1))


@pytest.mark.parametrize("kind", ["M8[s]", "m8[s]"])
def test_dates_compared(kind):
    v = np.array([0, 1, -1, 5, -(2**63), -(2**63), -(2**63) + 1, 2**63 - 1])
    a = np.repeat(v, len(v)).view(kind)
    b = np.tile(v, len(v)).view(kind)
    x, y = nr.asarray(a), nr.asarray(b)
    for name in ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"]:
        same(getattr(nr, name)(x, y), getattr(np, name)(a, b))


@pytest.mark.parametrize("dtype", ["f8", "f4"])
def test_unwrap(dtype):
    r = np.random.default_rng(8)
    for scale in [0.1, 3.0, 50.0]:
        p = np.cumsum(r.normal(size=(3, 500)) * scale, axis=1).astype(dtype)
        p[1, 100:300:7] += np.pi
        p[2, 250] = np.nan
        x = nr.asarray(p)
        for more in [{}, {"axis": 0}, {"discont": 4.0}, {"period": 1.5}, {"discont": 0.5, "period": 2.0}]:
            same(np.nan_to_num(np.asarray(nr.unwrap(x, **more))), np.nan_to_num(np.unwrap(p, **more)))


@pytest.mark.parametrize("dtype", ["f8", "f4", "i2", "u1", "c16", ">f8", "S3", "M8[s]"])
def test_append_and_take(dtype):
    r = np.random.default_rng(4)
    for n in [0, 1, 9, 511, 512, 513, 5000, 40_000]:
        a = (np.arange(n) % 251).astype("i8").astype(dtype)
        x = nr.asarray(a)
        same(nr.append(x, x[::-1]), np.append(a, a[::-1]))
        same(nr.append(x, x[:0]), np.append(a, a[:0]))
        if n:
            for at in [r.integers(0, n, n), r.integers(-n, n, 700), r.integers(-n, 0, 9)]:
                same(nr.take(x, nr.asarray(at)), np.take(a, at))
                same(x[nr.asarray(at)], a[at])
                same(nr.take(x[::-2], nr.asarray(at // 2)), np.take(a[::-2], at // 2))
            for bad in [n, -n - 1]:
                at = r.integers(0, n, 600)
                at[555] = bad
                with pytest.raises(IndexError) as expected:
                    np.take(a, at)
                with pytest.raises(IndexError) as got:
                    nr.take(x, nr.asarray(at))
                assert str(got.value) == str(expected.value)
