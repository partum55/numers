"""What the faster paths of common calls give, against NumPy: sizes around their limits, and what they leave to others."""

import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

SIZES = [0, 1, 7, 8, 9, 100, 129, 1000, 4097, 20_000]


def same(got, want):
    if isinstance(want, tuple):
        assert len(got) == len(want)
        for g, w in zip(got, want):
            same(g, w)
        return
    got = np.asarray(got)
    want = np.asarray(want)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(got, want)
    if want.dtype.kind == "f":  # -0.0 is not 0.0
        np.testing.assert_array_equal(np.signbit(got), np.signbit(want))


def both(f, *arrays):
    same(f(nr, *[nr.asarray(a) for a in arrays]), f(np, *arrays))


def floats(n, seed=0):
    r = np.random.default_rng([n, seed])
    a = r.normal(size=n)
    a[r.random(n) < 0.02] = np.nan
    a[r.random(n) < 0.02] = -0.0
    a[r.random(n) < 0.02] = 0.0
    return a


@pytest.mark.parametrize("n", SIZES)
def test_sort_and_partition(n):
    for a in (floats(n), np.random.default_rng(n).integers(-50, 50, n), np.random.default_rng(n).integers(-2**62, 2**62, n)):
        got, want = np.asarray(nr.sort(nr.asarray(a))), np.sort(a)
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(np.asarray(nr.unique(nr.asarray(a))), np.unique(a))  # either zero of 0.0 and -0.0
        for k in {0, n // 2, n - 1} if n else ():
            i = np.asarray(nr.argpartition(nr.asarray(a), k))
            p = np.asarray(nr.partition(nr.asarray(a), k))
            np.testing.assert_array_equal(np.sort(i), np.arange(n))
            for q in (a[i], p):
                np.testing.assert_array_equal(q[k], want[k])
                np.testing.assert_array_equal(np.sort(q[:k]), want[:k])
                np.testing.assert_array_equal(np.sort(q[k:]), want[k:])


@pytest.mark.parametrize("kind", ["float", "few", "signed zeros", "int"])
@pytest.mark.parametrize("n", [130, 160, 1000, 200_000])
def test_partition_of_many(n, kind):
    r = np.random.default_rng(n)
    a = {"float": r.normal(size=n), "few": r.integers(0, 3, n) / 2, "signed zeros": r.choice([0.0, -0.0, 1.0, -1.0], n),
         "int": r.integers(-n, n, n)}[kind]
    want = np.sort(a)
    for kth in (0, n // 3, n - 1, (5, n // 2, n - 2)):
        p = np.asarray(nr.partition(nr.asarray(a), kth))
        i = np.asarray(nr.argpartition(nr.asarray(a), kth))
        np.testing.assert_array_equal(np.sort(p), want)
        np.testing.assert_array_equal(np.sort(i), np.arange(n))
        for q in (p, a[i]):
            for k in np.atleast_1d(kth):
                assert q[k] == want[k] and (q[:k] <= q[k]).all() and (q[k:] >= q[k]).all()


@pytest.mark.parametrize("n", SIZES[1:])
def test_searches(n):
    r = np.random.default_rng(n)
    plain, i, j = r.normal(size=n), r.integers(0, 5, n), r.integers(0, 40, n)
    for a in (plain, floats(n), i):
        both(lambda m, x: m.argmax(x), a)
        both(lambda m, x: m.argmin(x), a)
    both(lambda m, x: m.bincount(x), j)
    both(lambda m, x, y: m.lexsort((x, y)), j, i)
    both(lambda m, x, y: m.lexsort((x, y)), j, plain)
    both(lambda m, x, y: m.lexsort((x, y)), i, floats(n))
    for order in "CF":
        both(lambda m, x, y: m.ravel_multi_index((x, y), (5, 40), order=order), i, j)
        both(lambda m, x: m.unravel_index(x, (7, 1, 40), order=order), r.integers(0, 280, n))
    both(lambda m, x, y: m.ravel_multi_index((x, y), (5, 40), mode=("clip", "wrap")), i - 3, j * 9 - 60)


def test_multi_index_errors():
    a = nr.arange(600)
    with pytest.raises(ValueError, match="invalid entry in coordinates array"):
        nr.ravel_multi_index((a, a), (600, 599))
    with pytest.raises(ValueError, match="invalid entry in coordinates array"):
        nr.ravel_multi_index((a - 1, a), (600, 600))
    with pytest.raises(ValueError, match="index 599 is out of bounds for array with size 599"):
        nr.unravel_index(a, (599,))
    big = np.array([2**62 - 1, 2**61, 0])
    both(lambda m, x: m.unravel_index(x, (2**31, 2**31)), big)


@pytest.mark.parametrize("n", SIZES)
def test_index_put_and_join(n):
    r = np.random.default_rng(n)
    a = r.normal(size=max(n, 1))
    i = r.integers(-len(a), len(a), n)
    both(lambda m, x, k: x[k], a, i)
    both(lambda m, x, k: x[k], a, a > 0)
    both(lambda m, x, k: m.take(x, k), a, i)

    def put(m, x, k, v):
        x = m.array(x)
        m.put(x, k, v)
        return x

    for v in (np.array([1.5]), np.arange(3.0), np.arange(float(n + 2))):
        both(put, a, i, v)
    both(lambda m, x, y: m.concatenate((x, y, x)), a, i.astype(float))
    both(lambda m, x, y: m.concatenate((x, y)), a, i)
    both(lambda m, x, y: m.hstack((x, y)), a, a)
    both(lambda m, x, y: m.column_stack((x, y)), a, a)
    both(lambda m, x: m.repeat(x, 3), a)


def test_put_changes_nothing_on_an_error():
    a = nr.zeros(5)
    with pytest.raises(IndexError, match="index 5 is out of bounds"):
        nr.put(a, [0, 5], 1.0)
    assert not a.any()


@pytest.mark.parametrize("dtype", ["?", "i1", "u4", "i8", "f4"])
@pytest.mark.parametrize("n", [1, 5, 1023, 1025, 9000])
def test_mixed_dtypes(dtype, n):
    r = np.random.default_rng(n)
    x = r.integers(0, 2 if dtype == "?" else 100, n).astype(dtype)
    y = r.normal(size=n)
    for f in (lambda m, a, b: a * b, lambda m, a, b: b - a, lambda m, a, b: a[::-1] + b, lambda m, a, b: a < b,
              lambda m, a, b: a[:1] * b):
        both(f, x, y)
        both(f, x, r.integers(-9, 9, n))
    both(lambda m, a: a.sum(axis=0), x)
    both(lambda m, a: a.sum(axis=1), np.tile(x, (3, 1)))
    both(lambda m, a: m.prod(a[:20].reshape(-1, 1), axis=1), x)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u1"])
def test_divmod(dtype):
    r = np.random.default_rng(3)
    x, y = r.integers(-120, 120, 5000).astype(dtype), r.integers(-9, 9, 5000).astype(dtype)
    if dtype[0] == "f":
        special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-310, 3.0, -3.0, 1e300], dtype=dtype)
        pairs = np.array(np.meshgrid(special, special)).reshape(2, -1)
        x = np.concatenate([x / 7, pairs[0], r.normal(size=999) * 1e18]).astype(dtype)
        y = np.concatenate([y / 3, pairs[1], r.normal(size=999)]).astype(dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        both(lambda m, a, b: m.divmod(a, b), x, y)
        both(lambda m, a, b: a % b, x, y)
        both(lambda m, a, b: a // b, x, y)
        both(lambda m, a, b: m.fmod(a, b), x, y)


NAT = np.datetime64("NaT")


def dates(n, unit="s", low=-(10**9), high=2 * 10**9):
    r = np.random.default_rng(n)
    a = r.integers(low, high, n).astype(f"M8[{unit}]")
    a[r.random(n) < 0.05] = NAT
    return a


@pytest.mark.parametrize("n", [1, 8, 100, 5000])
def test_date_arithmetic(n):
    d, e = dates(n), dates(n + 1)[:n]
    t = (d - e)[::-1].copy()
    for f in (lambda m, x, y: x - y, lambda m, x, y: x < y, lambda m, x, y: x <= y, lambda m, x, y: x == y,
              lambda m, x, y: x != y, lambda m, x, y: x > y, lambda m, x, y: x >= y, lambda m, x, y: m.maximum(x, y),
              lambda m, x, y: m.minimum(x, y), lambda m, x, y: m.fmax(x, y), lambda m, x, y: m.fmin(x, y)):
        both(f, d, e)
        both(f, t, t[::-1].copy())
        both(f, d, e[:1])
    both(lambda m, x, y: x + y, d, t)
    both(lambda m, x, y: x + y, d, np.arange(n).astype("m8[D]"))
    both(lambda m, x: x * 3, t)
    for g in (m_sum, m_mean):
        both(g, t)
        both(g, np.arange(n).astype("m8[ms]"))
        both(g, np.arange(3 * n).reshape(n, 3).astype("m8[ms]"))
    both(lambda m, x: m.isnat(x), d)


def m_sum(m, x):
    return x.sum(axis=0)


def m_mean(m, x):
    return x.mean(axis=-1)


@pytest.mark.parametrize(("kind", "units"), [("M8", ["D", "h", "7m", "s", "25ms", "us", "ns"]), ("m8", ["W", "2D", "h", "s", "10us"])])
def test_date_units(kind, units):
    for u in units:
        for v in units:
            both(lambda m, x: x.astype(f"{kind}[{v}]"), np.array([0, 1, -1, 86399, 86400, -86400, 12345, -98765], dtype="i8").astype(f"{kind}[{u}]"))
    ns = np.array([1_700_000_000_123_456_789, -1, 0], dtype="i8").astype(f"{kind}[ns]")
    both(lambda m, x: x.astype(f"{kind}[s]"), ns)


def test_date_overflow():
    top = np.array([2**62, 5]).astype("m8[s]")
    a = nr.asarray(top)
    with pytest.raises(OverflowError):
        a + a
    with pytest.raises(OverflowError):
        a.astype("m8[ms]")
    same((a[1:] + a[1:]), top[1:] + top[1:])


@pytest.mark.parametrize("unit", ["Y", "M", "W", "D", "3h", "m", "s", "ms", "us", "ns", "ps"])
def test_dates_as_text(unit):
    top = {"Y": 60, "M": 800, "W": 3000, "D": 20_000, "3h": 10**5, "m": 10**7, "s": 10**9}.get(unit, 10**15)
    d = dates(300, unit, -top, top)
    both(lambda m, x: m.datetime_as_string(x), d)
    both(lambda m, x: m.datetime_as_string(x, unit="auto"), d)
    if unit not in {"Y", "M", "W"}:
        both(lambda m, x: m.datetime_as_string(x, unit="D", casting="unsafe"), d)
    odd = np.array(["0000-01-01", "9999-12-31", "-0001-03-01", "10000-01-01", "2000-02-29"], dtype="M8[D]")
    both(lambda m, x: m.datetime_as_string(x), odd)


@pytest.mark.parametrize("roll", ["forward", "backward", "following", "modifiedfollowing", "nat"])
def test_business_days(roll):
    d = np.arange(-20, 20).astype("M8[D]")
    d[3] = NAT
    for offset in (0, 1, 5, -1, -7, 23):
        for kw in ({}, {"weekmask": "1010001"}, {"holidays": ["1970-01-01", "1970-01-05"]}):
            both(lambda m, x: m.busday_offset(x, offset, roll=roll, **kw), d)


def test_strings():
    r = np.random.default_rng(5)
    s = np.array(["", "0", "000", "a", "+7", "-12", "00120", "12012", "été 0", "0" * 12] + [str(k) for k in r.integers(0, 10**6, 500)])
    for x in (s, s[::2], s.reshape(3, 170), s.astype(">U12"), np.char.encode(s, "utf-8")):
        zero = b"0" if x.dtype.kind == "S" else "0"
        both(lambda m, a: m.strings.str_len(a), x)
        for name in ("strip", "lstrip", "rstrip"):
            both(lambda m, a: getattr(m.strings, name)(a, zero), x)
            both(lambda m, a: getattr(m.strings, name)(a), x)
        for name in ("find", "rfind", "count", "startswith", "endswith"):
            both(lambda m, a: getattr(m.strings, name)(a, zero), x)
        both(lambda m, a: m.strings.add(a, a), x)
        both(lambda m, a: m.strings.zfill(a, 7), x)
        if x.dtype.isnative:
            both(lambda m, a: m.strings.upper(a), x)


def test_views_and_calls():
    a = np.arange(24.0).reshape(4, 6)
    for f in (lambda m, x: x[1], lambda m, x: x[::2], lambda m, x: x[:, 1], lambda m, x: x[-10**30:10**30], lambda m, x: x[..., None],
              lambda m, x: x.ravel(), lambda m, x: x.T.ravel(), lambda m, x: m.flip(x), lambda m, x: m.flipud(x), lambda m, x: x.squeeze(),
              lambda m, x: m.add(x, x), lambda m, x: m.sqrt(x), lambda m, x: x.sum(), lambda m, x: x.T.mean(), lambda m, x: m.trace(x),
              lambda m, x: m.frombuffer(b"\x01\x02\x03\x04", dtype="u1"), lambda m, x: x.T + x.T, lambda m, x: x[:, ::-1] + 1):
        both(f, a)
    x = nr.asarray(a)
    assert (x.T + x.T).flags.f_contiguous
    assert x.squeeze() is x
