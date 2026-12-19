"""The functions that 1.0.0-rc.4 made faster give what NumPy gives: take, extremes, fft,
quantiles and boolean masks, on the shapes, dtypes and layouts that took the new paths."""

import pytest

import numers as nr
from test_tricks import check, same

np = pytest.importorskip("numpy")

R = np.random.default_rng(7)
U = R.random(3001)
M = R.random(3001) > 0.5
I = R.integers(-50, 50, 3001)
A = R.random((70, 43))
MA = R.random((70, 43)) > 0.3
NAN = U.copy()
NAN[::5] = np.nan


def data(**kw):
    return {k: (lambda xp, v=v: xp.asarray(v)) for k, v in kw.items()}


@pytest.mark.parametrize("code", [
    "a[[3, -1, 0, 3]]", "a[xp.asarray(I) % 3001]", "a.take(xp.asarray(I))", "xp.take(a, [5, 2], mode='wrap')",
    "xp.take(A, [1, 0, 69], axis=0)", "xp.take(A, [42, 0], axis=1)", "A[[1, 2], [3, 4]]", "A[:, [0, 42, 1]]",
    "A[::2][[1, 3]]", "A.T[[0, 5]]", "xp.take_along_axis(A, xp.argsort(A, axis=1), axis=1)",
    "xp.take_along_axis(A, xp.argsort(A, axis=0)[:3], axis=0)", "a.take([3001])", "a[[-3002]]",
])
def test_take(code):
    check(code, **data(a=U, A=A, I=I))


@pytest.mark.parametrize("code", [
    "x.max()", "x.min()", "x.argmax()", "x.argmin()", "xp.nanmax(x)", "xp.nanmin(x)", "xp.maximum.reduce(x)",
    "X.max(axis=0)", "X.max(axis=1)", "X.argmax(axis=0)", "X.argmin(axis=1)", "xp.nanmax(X, axis=1)",
    "xp.nanmin(X, axis=0)", "X.T.max(axis=1)", "X[::3].argmax(axis=1)", "X.max(axis=(0, 1))",
])
@pytest.mark.parametrize("which", ["float", "int", "f32", "nan", "ties"])
def test_extremes(code, which):
    x = {"float": U, "int": I, "f32": U.astype(np.float32), "nan": NAN, "ties": (I % 3).astype(float)}[which]
    X = x[:3000].reshape(60, 50)
    check(code, **data(x=x, X=X))


def test_extremes_first_of_ties_and_nan():
    x = np.zeros(100_003)
    x[[7, 90_000, 100_002]] = 5.0
    check("x.argmax()", **data(x=x))
    x[50_000] = np.nan
    check("x.argmax()", **data(x=x))
    check("x.max()", **data(x=x))
    check("xp.nanargmax(x)", **data(x=x))


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7, 12, 30, 64, 97, 100, 128, 1000, 1024, 4097, 65_537])
@pytest.mark.parametrize("fn", ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft"])
def test_fft_lengths(fn, n):
    x = R.random(n) + (1j * R.random(n) if fn in ("fft", "ifft", "hfft") else 0)
    if n == 1 and fn in ("irfft", "hfft"):
        # Both give zero output points; NumPy and numers raise ValueError.
        for f in (np.fft.__dict__[fn], __import__("numers").fft.__dict__[fn]):
            with pytest.raises(ValueError):
                f(x)
        return
    ours = __import__("numers").fft.__dict__[fn](__import__("numers").asarray(x))
    theirs = getattr(np.fft, fn)(x)
    np.testing.assert_allclose(np.asarray(ours), theirs, rtol=1e-9, atol=1e-9 * max(1, n))
    assert np.asarray(ours).dtype == theirs.dtype and np.asarray(ours).shape == theirs.shape


@pytest.mark.parametrize("code", [
    "xp.percentile(x, 90)", "xp.quantile(x, [0, 0.1, 0.5, 1])", "xp.nanpercentile(n, [5, 50, 95])",
    "xp.nanquantile(n, 0.3, method='lower')", "xp.nanquantile(n, 0.3, method='nearest')",
    "xp.nanquantile(N, 0.7, axis=1)", "xp.nanmedian(N, axis=0)", "xp.median(x)", "xp.quantile(i, 0.25)",
    "xp.nanpercentile(xp.full(5, xp.nan), 50)", "xp.quantile(x, 0.5, method='inverted_cdf')",
    "xp.quantile(x, [0.4, 0.9], weights=xp.ones(3001), method='inverted_cdf')",
])
def test_quantiles(code):
    check(code, **data(x=U, n=NAN, N=NAN[:3000].reshape(60, 50), i=I))


@pytest.mark.parametrize("code", [
    "a[m]", "a[a > 0.5]", "A[MA]", "A[MA[:, 0]]", "A.T[MA.T]", "A[::2][MA[::2, 0]]", "i[m]", "(a + 1j)[m]",
    "a[xp.zeros(3001, bool)]", "A[xp.ones((70, 43), bool)]", "a.compress(m)", "xp.compress(m[:100], a)",
    "xp.compress(MA[0], A, axis=1)", "xp.compress(MA[:, 1], A, axis=0)", "xp.compress([0, 1], A, axis=1)",
    "xp.compress(m, a[:10])", "xp.extract(MA, A)", "xp.extract(A > 0.5, A)", "m.nonzero()", "MA.nonzero()",
    "xp.nonzero(i)", "xp.nonzero(A > 0.9)", "xp.flatnonzero(MA)", "xp.argwhere(m)", "xp.argwhere(MA)",
    "xp.argwhere(i)", "xp.where(m)", "xp.count_nonzero(m)", "xp.count_nonzero(MA)", "xp.count_nonzero(i)",
    "xp.count_nonzero(MA[::2])", "xp.count_nonzero(MA, axis=0)",
])
def test_mask_reads(code):
    check(code, **data(a=U, m=M, A=A, MA=MA, i=I))


@pytest.mark.parametrize("code", [
    "a = x.copy(); a[m] = 0", "a = x.copy(); a[m] = -a[m]", "a = x.copy(); a[m] = x[: m.sum()]",
    "a = x.copy(); a[m] = 7", "a = i.copy(); a[m] = 2.9", "a = X.copy(); a[MA] = 1", "a = X.copy(); a[MA[:, 0]] = 2",
    "a = X.copy(); a[MA[:, 0]] = X[0]", "a = X.copy(); a[MA] = X[MA][::-1]", "a = x.copy(); a[a > 0.5] = a[::-1][a > 0.5]",
    "a = x.copy(); a[m] = [1, 2]", "a = X.copy(); a[MA] = X", "a = X.T.copy(); a[MA.T] = 0", "a = X.T; a[MA.T] = 0",
    "a = x.copy(); a[m] = []", "a = x.copy(); a[xp.zeros(3001, bool)] = []", "a = m.copy(); a[a] = False",
    "a = x.copy(); xp.putmask(a, m, 0)", "a = x.copy(); xp.putmask(a, m, -a)", "a = x.copy(); xp.putmask(a, m, [1, 2, 3])",
    "a = X.copy(); xp.putmask(a, MA, X[::-1])", "a = x.copy(); xp.putmask(a, a > 0.5, a)", "a = i.copy(); xp.putmask(a, m, 1.5)",
    "a = x.copy(); xp.putmask(a, m, [])", "a = X.T; xp.putmask(a, MA.T, 3)", "a = x.copy(); xp.place(a, m, 0)",
    "a = x.copy(); xp.place(a, m, [1, 2, 3])", "a = x.copy(); xp.place(a, m, -x)", "a = x.copy(); xp.place(a, m, [])",
    "a = X.copy(); xp.place(a, MA, [5])", "a = X.T; xp.place(a, MA.T, [1, 2])",
])
def test_mask_writes(code):
    check(code, **data(x=U, m=M, X=A, MA=MA, i=I))


SPECIAL = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, -1e-310, 2.2e-308, 1e308, 0.75, 0.5, 3.0, -12.5])
F32 = np.concatenate([SPECIAL, U]).astype(np.float32)
F32[[0, 1]] = [1e-45, -3e-40]  # float32 subnormals


@pytest.mark.parametrize("code", [
    "xp.frexp(s)", "xp.frexp(f)", "xp.frexp(u)", "xp.frexp(U2)", "xp.frexp(U2.T)", "xp.frexp(i)", "xp.frexp(u[::3])",
    "xp.frexp(xp.asarray(2.5))", "xp.frexp(s.astype(xp.float16))", "xp.modf(s)", "xp.modf(f)", "xp.modf(U2.T)",
    "xp.ldexp(s, 3)", "xp.ldexp(u, i)", "xp.ldexp(f, i[:3014] % 40)", "xp.ldexp(s, 1100)", "xp.ldexp(s, -1100)",
    "xp.ldexp(xp.full(5, 0.75), xp.asarray([-1075, -1074, 1023, 1024, 2000]))", "xp.ldexp(f, 200)",
    "xp.ldexp(f, -160)",
])
def test_float_parts(code):
    check(code, **data(s=SPECIAL, f=F32, u=U, i=I, U2=A))


@pytest.mark.parametrize("code", [
    "xp.histogram(u)", "xp.histogram(u, 50)", "xp.histogram(u, 7, range=(0.2, 0.6))", "xp.histogram(i, 9)",
    "xp.histogram(f, 13)", "xp.histogram(u, [0, 0.1, 0.5, 1])", "xp.histogram(u, xp.asarray([0, 0.3, 0.9]))",
    "xp.histogram(u, 20, weights=u)", "xp.histogram(u, 20, density=True)", "xp.histogram(U2, 11)",
    "xp.histogram(u, 'auto')", "xp.histogram(u, 'fd')", "xp.histogram(u[:0], 5)", "xp.histogram(xp.ones(9), 4)",
    "xp.histogram(xp.arange(10.0), 10)", "xp.histogram(xp.asarray([0.0, 1e-300, 1.0]), 3)",
    "xp.histogram(xp.asarray([1.0, 2.0, xp.nan]), 3)", "xp.histogram(u, 5, range=(0.5, 0.1))",
    "xp.histogram(u, 5, range=(0, xp.inf))", "xp.histogram_bin_edges(u, 50)", "xp.histogram_bin_edges(i, 'sturges')",
    "xp.histogram_bin_edges(f, 6)", "xp.histogram_bin_edges(U2.T, 8)", "xp.histogram_bin_edges(n, 4)",
])
def test_histogram(code):
    check(code, text=False, **data(u=U, i=I, f=F32[13:], n=NAN, U2=A))


@pytest.mark.parametrize("code", [
    "xp.pad(u, 3)", "xp.pad(U2, 2)", "xp.pad(U2, (1, 2))", "xp.pad(U2, ((1, 2), (0, 3)))", "xp.pad(U2, 2, constant_values=7)",
    "xp.pad(U2, {1: 3})", "xp.pad(i, 0)", "xp.pad(u, -1)", "xp.pad(u, 2.5)", "xp.pad(u, True)", "xp.pad(U2.T, 1)",
    "xp.pad(U2, 2, mode='edge')", "xp.pad(m, 2)",
    "xp.clip(u, 0.2, 0.8)", "u.clip(0.2, 0.8)", "xp.clip(n, 0.2, 0.8)", "xp.clip(u, xp.nan, 0.8)", "xp.clip(u, 0.8, 0.2)",
    "xp.clip(i, -3, 4)", "xp.clip(f, 0.1, 0.5)", "xp.clip(U2.T, 0.3, 0.6)", "xp.clip(u, u[::-1], 0.9)", "xp.clip(u, None, 0.4)",
    "a = u.copy(); xp.clip(a, 0.3, 0.4, out=a)", "a = xp.zeros(3001); xp.clip(u, 0.1, 0.2, out=a)",
    "xp.clip(xp.asarray([-0.0, 0.0]), 0.0, 0.0)", "xp.clip(xp.asarray([-0.0, 0.0]), -0.0, -0.0)",
    "xp.full(7, 2.5)", "xp.full((3, 4), 7, dtype=xp.int8)", "xp.full((2, 3), -0.0, order='F')", "xp.full(5, xp.nan)",
    "xp.full(4, True)", "xp.full((2, 2), 1 + 2j)", "xp.full(3, [1, 2, 3])", "xp.full((0, 3), 1.0)",
    "u.copy()", "U2.copy()", "U2.T.copy()", "U2.copy(order='F')", "xp.copy(i)", "m.copy()",
])
def test_rc3_costs(code):
    check(code, **data(u=U, i=I, f=F32[13:], n=NAN, m=M, U2=A))


BIG = R.standard_normal(100_003) * 1e3
BIG32 = BIG.astype(np.float32)
BIGI = R.integers(-2**62, 2**62, 100_003)
BIGN = BIG.copy()
BIGN[R.random(100_003) < 0.1] = np.nan


@pytest.mark.parametrize("n", [7, 8, 129, 8191, 8192, 8193, 16385, 100_003])
@pytest.mark.parametrize("code", [
    "x.sum()", "x.mean()", "x.var()", "x.std()", "xp.add.reduce(x)", "xp.nansum(x)", "xp.nanmean(x)",
    "xp.nanvar(x)", "f.sum()", "f.mean()", "f.var()", "f.sum(dtype=xp.float64)", "i.mean()", "i.var()",
    "x.sum(initial=5.0)", "xp.average(x)", "xp.nansum(y)", "xp.nanmean(y)", "xp.nanvar(y)", "xp.nanstd(y)",
    "xp.nanmean(g)", "xp.nanvar(g)",
])
def test_sums(code, n):
    """Bit for bit: NumPy sums a whole array pairwise when it needs no cast, and in blocks of 8192
    when it casts (an integer mean); the threads must not change either."""
    check(code, **data(x=BIG[:n], f=BIG32[:n], i=BIGI[:n], y=BIGN[:n], g=BIGN[:n].astype(np.float32)))


FLAGGED = np.concatenate([R.standard_normal(700), [1e200, -1e200, 0.0, -0.0, 1e-310, np.inf, -np.inf, np.nan, 1e-160]])


@pytest.mark.parametrize("code", [
    "x * x", "x + x", "x - y", "x / y", "xp.square(x)", "xp.sqrt(x)", "x ** 2", "x ** -1", "x ** 0.5", "x ** 2.0",
    "xp.reciprocal(x)", "xp.log(x)", "xp.multiply(x[::-3], y[::3])", "xp.add(x, 1e308)",
    "xp.subtract(x[5], x)", "f * f", "xp.sqrt(f)", "xp.divide(f, 0.0)",
])
@pytest.mark.parametrize("cut", [slice(None), slice(0, 700), slice(300, None), slice(1, None, 2), slice(700, None), slice(704, 705)])
def test_float_errors(code, cut):
    """The checks of floating-point errors, now made per block of results, still raise exactly what
    NumPy raises, with the ufunc NumPy names (`x ** 2` is `square`)."""
    def run(xp):
        x = xp.asarray(FLAGGED[cut])
        y = xp.asarray(FLAGGED[::-1][cut])
        f = xp.asarray(FLAGGED[cut].astype(np.float32))
        with xp.errstate(all="raise"):
            try:
                return eval(code)
            except (FloatingPointError, IndexError) as e:
                return e
    ours, theirs = run(nr), run(np)
    if isinstance(theirs, Exception):
        assert type(ours) is type(theirs)
        assert not isinstance(theirs, FloatingPointError) or str(ours) == str(theirs)
    else:
        same(ours, theirs)


ZEROS = np.zeros(5000)
ONE = ZEROS.copy()
ONE[4321] = -0.5


@pytest.mark.parametrize("code", [
    "z.any()", "z.all()", "o.any()", "o.all()", "u.any()", "u.all()", "n.any()", "n.all()", "b.any()", "b.all()",
    "xp.any(o, where=o > 0)", "o.any(keepdims=True)", "z[::3].any()",
    "(o * 1j).any()", "(o * 1j).all()", "(z + 0j).any()", "(b + 1j).all()",
    "xp.arange(7)", "xp.arange(-5, 300, 7, dtype=xp.int8)", "xp.arange(250, 0, -3, dtype=xp.uint8)",
    "xp.arange(2**62, 2**62 + 10)", "xp.arange(0, 2**64 - 1, 2**61, dtype=xp.uint64)", "xp.arange(5, dtype=xp.int16)",
    "xp.arange(300, dtype=xp.int8)", "xp.arange(3, -3)", "xp.arange(0)",
])
def test_any_all_arange(code):
    check(code, **data(z=ZEROS, o=ONE, u=U, n=NAN, b=M))


@pytest.mark.parametrize("code", [
    "xp.linalg.vector_norm(x)", "xp.linalg.vector_norm(f)", "xp.linalg.vector_norm(i)", "xp.linalg.vector_norm(X)",
    "xp.linalg.vector_norm(X.T)", "xp.linalg.vector_norm(x, keepdims=True)", "xp.linalg.vector_norm(X, keepdims=True)",
    "xp.dot(i, i)", "xp.vdot(i, b)", "xp.dot(b, b)",
    "xp.linalg.norm(xp.zeros(0))", "xp.linalg.norm(X, 'fro').shape", "xp.linalg.norm(x, keepdims=True).shape",
])
def test_norm_dot(code):
    """vector_norm sums the squares pairwise, as NumPy does, so it is the same to the bit, and so
    are integer dots."""
    check(code, **data(x=BIG[:10_001], f=BIG32[:20_000], i=I, X=BIG[:10_000].reshape(100, 100), b=M.astype(np.int64)))


@pytest.mark.parametrize("n", [1, 31, 33, 1000, 65_537, 100_003])
def test_float_dot_close(n):
    """Float dots sum in another order than NumPy's BLAS, so they agree to rounding, no further."""
    for v in (BIG[:n], BIG32[:n]):
        ours, theirs = nr.dot(nr.asarray(v), nr.asarray(v[::-1].copy())), np.dot(v, v[::-1])
        assert np.asarray(ours).dtype == theirs.dtype
        np.testing.assert_allclose(np.asarray(ours), theirs, rtol=1e-12 if v.dtype == np.float64 else 2e-5)
        np.testing.assert_allclose(float(nr.linalg.norm(nr.asarray(v))), np.linalg.norm(v), rtol=1e-6)
        np.testing.assert_allclose(float(nr.inner(nr.asarray(v), nr.asarray(v))), np.inner(v, v), rtol=1e-6)


@pytest.mark.parametrize("code", [
    "xp.insert(u, xp.arange(0, 3001, 10), 0.0)", "xp.insert(u, 5, [1.0, 2.0])", "xp.insert(u, [0, 3001], 7)",
    "xp.insert(u, [5, 2, 5], [1, 2, 3])", "xp.insert(i, xp.asarray([3, -1]), 9)", "xp.insert(U2, 1, 5.0)",
    "xp.insert(U2, [1, 4], 5.0, axis=1)", "xp.insert(u, slice(0, 30, 7), -1.0)", "xp.insert(u, xp.asarray(m[:3001]), 0.0)",
    "xp.delete(u, xp.arange(0, 3001, 10))", "xp.delete(u, [-1, 0])", "xp.delete(U2, [0, 5], axis=0)",
    "xp.delete(u, slice(None, None, 3))", "xp.delete(i, xp.asarray([1, 1, 2], dtype=xp.uint8))",
    "xp.insert(u, xp.asarray([3001], dtype=xp.uint64), 1.0)", "xp.delete(u, [3001])",
    "xp.inner(i, i)", "xp.inner(m, m)",
])
def test_insert_delete_inner(code):
    check(code, **data(u=U, i=I, m=M, U2=A))


@pytest.mark.parametrize("a, value", [
    (np.array(["a", "bb", "ccc"]), "dd"), (np.array([b"a", b"bb", b"ccc"]), b"dd"),
    (np.array(["2020-01-01", "2021-02-03", "NaT"], "M8[D]"), np.datetime64("2022-01-01")),
], ids=["str", "bytes", "datetime"])
def test_insert_delete_of_new_dtypes(a, value):
    """The fast paths are for numbers; strings and times still work."""
    ours = nr.asarray(a)
    for mine, theirs in ((nr.delete(ours, [1]), np.delete(a, [1])), (nr.insert(ours, 1, nr.asarray(np.array(value))), np.insert(a, 1, value))):
        mine = np.asarray(mine)
        assert mine.dtype == theirs.dtype and mine.astype(str).tolist() == theirs.astype(str).tolist()


MODF = np.array([0.0, -0.0, 1.5, -2.5, 3.0, -4.0, 1e300, -1e-310, np.inf, -np.inf, np.nan, 0.3])


@pytest.mark.parametrize("code", [
    "xp.diff(u)", "xp.diff(u, 3)", "xp.diff(U2, axis=0)", "xp.diff(U2, 2, axis=1)", "xp.diff(U2.T)",
    "xp.diff(i)", "xp.diff(i.astype(xp.int8))", "xp.diff(m)", "xp.diff(u, 0)", "xp.diff(u[:1])",
    "xp.diff(u, prepend=0.5, append=[1.0, 2.0])", "xp.ediff1d(U2)", "xp.ediff1d(i, to_begin=[9], to_end=7)",
    "xp.ediff1d(u[:1])", "xp.modf(u * 100 - 50)", "xp.modf(xp.asarray(MODF))",
    "xp.modf(xp.asarray(MODF).astype(xp.float32))", "xp.modf(U2.T)",
])
def test_diff_modf(code):
    check(code, **data(u=U, i=I, m=M, U2=A, MODF=MODF))


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("n", [3072, 3073, 6144, 6145, 300_000])
def test_modf_sizes(n, dtype):
    """Short arrays take one loop, long ones another."""
    x = np.resize(np.concatenate([MODF, U * 100 - 50]), n).astype(dtype)
    for ours, theirs in zip(nr.modf(nr.asarray(x)), np.modf(x)):
        ours = np.asarray(ours)
        assert ours.dtype == theirs.dtype
        np.testing.assert_array_equal(ours, theirs)
        np.testing.assert_array_equal(np.signbit(ours), np.signbit(theirs))


def test_diff_overflow_warning():
    """`diff` and `ediff1d` subtract with the ufunc, so they warn (or raise) as NumPy does."""
    for xp in (nr, np):
        x = xp.asarray([-1e308, 1e308])
        for f in (xp.diff, xp.ediff1d):
            with pytest.warns(RuntimeWarning, match="overflow encountered in subtract"):
                f(x)
            with xp.errstate(over="raise"), pytest.raises(FloatingPointError, match="in subtract"):
                f(x)


@pytest.mark.parametrize("n", [2, 4, 16, 32, 64, 512, 1024, 2048])
def test_short_ffts(n):
    """Powers of two up to 1024 take the radix-2 path; along either axis and in 2-D."""
    z = R.random((3, n)) + 1j * R.random((3, n))
    for code in ("xp.fft.fft(z)", "xp.fft.ifft(z, axis=0)", "xp.fft.fft2(z)", "xp.fft.rfft(z.real)",
                 "xp.fft.irfft(z)", "xp.fft.fft(z.astype(xp.complex64))"):
        ours = eval(code, {"xp": nr, "z": nr.asarray(z)})
        theirs = eval(code, {"xp": np, "z": z})
        assert (ours.shape, ours.dtype.name) == (theirs.shape, theirs.dtype.name), code
        tol = 1e-5 if theirs.dtype == np.complex64 else 1e-12
        np.testing.assert_allclose(np.asarray(ours), theirs, rtol=tol, atol=tol * n, err_msg=code)
