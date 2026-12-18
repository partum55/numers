"""The functions that 1.0.0-rc.4 made faster give what NumPy gives: take, extremes, fft,
quantiles and boolean masks, on the shapes, dtypes and layouts that took the new paths."""

import pytest

from test_tricks import check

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
