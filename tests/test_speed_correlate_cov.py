"""correlate and convolve take one tap at a time across blocks of outputs, cov and corrcoef of real data
read float64 once and use the dot kernel, and integer index arrays are read with one cast, since 1.0.0.
correlate and convolve give the same bits as before (same products in the same order)."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(43)


def direct(a, v, mode, conv):
    # The old definition: each output a running sum from its first product, in order.
    a = list(a)
    v = list(v)
    if conv:
        if len(v) > len(a):
            a, v = v, a
        v = v[::-1]
    elif np.iscomplexobj(np.asarray(v)):
        v = [np.conj(x) for x in v]
    n, m = len(a), len(v)
    full = n + m - 1
    start = {"full": 0, "same": (m - 1) // 2 if n >= m else n // 2, "valid": min(n, m) - 1}[mode]
    length = {"full": full, "same": max(n, m), "valid": max(n, m) - min(n, m) + 1}[mode]
    out = []
    for idx in range(length):
        k = start + idx
        lo, hi = max(0, k + 1 - m), min(n, k + 1)
        acc = None
        for i in range(lo, hi):
            p = a[i] * v[m - 1 + i - k]
            acc = p if acc is None else acc + p
        out.append(acc)
    return out


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u1", "c16"])
@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_correlate_convolve_same_bits(dtype, mode):
    for n, m in [(1, 1), (7, 3), (3, 7), (50, 10), (5000, 13), (40_000, 5)]:
        a = (R.standard_normal(n) * 10).astype(dtype)
        v = (R.standard_normal(m) * 10).astype(dtype)
        if dtype == "c16":
            a = a + 1j * a[::-1]
            v = v - 0.5j * v
        for conv in (False, True):
            f = nr.convolve if conv else nr.correlate
            ours = np.asarray(f(nr.asarray(a), nr.asarray(v), mode=mode))
            if n * m <= 5000 * 13:
                with np.errstate(all="ignore"):
                    want = np.asarray(direct(a, v, mode, conv), dtype=ours.dtype)
                np.testing.assert_array_equal(ours, want)
            ref = (np.convolve if conv else np.correlate)(a, v, mode=mode)
            np.testing.assert_allclose(ours, ref, rtol=1e-4 if dtype == "f4" else 1e-12,
                                       atol=1e-3 if dtype == "f4" else 1e-9)


@pytest.mark.parametrize("dtype", ["f8", "f4", "f2", "i8", "?"])
def test_cov_corrcoef(dtype):
    for shape in [(3, 7), (1, 20), (20,), (10, 2000), (2000, 4), (5, 1)]:
        x = (R.standard_normal(shape) * 3).astype(dtype) if dtype != "?" else R.random(shape) < 0.5
        for rowvar in (True, False):
            for ddof in (None, 0, 2):
                with np.errstate(all="ignore"), nr.errstate(all="ignore"):
                    ours = np.asarray(nr.cov(nr.asarray(x), rowvar=rowvar, ddof=ddof))
                    want = np.cov(x, rowvar=rowvar, ddof=ddof)
                # float32 and float16 give their own dtype where NumPy gives float64: as before.
                assert ours.shape == want.shape and (ours.dtype == want.dtype or dtype in ("f4", "f2"))
                tol = {"f4": 1e-4, "f2": 2e-2}.get(dtype, 1e-10)
                np.testing.assert_allclose(ours, want, rtol=tol, atol=tol)
            with np.errstate(all="ignore"), nr.errstate(all="ignore"):
                np.testing.assert_allclose(np.asarray(nr.corrcoef(nr.asarray(x), rowvar=rowvar)),
                                           np.corrcoef(x, rowvar=rowvar), rtol=1e-3 if dtype in "f4 f2" else 1e-10,
                                           atol=1e-3 if dtype in "f4 f2" else 1e-10)
    x = R.standard_normal((4, 50))
    y = R.standard_normal((2, 50))
    np.testing.assert_allclose(np.asarray(nr.cov(nr.asarray(x), nr.asarray(y))), np.cov(x, y))
    w = R.integers(1, 4, 50)
    np.testing.assert_allclose(np.asarray(nr.cov(nr.asarray(x), fweights=nr.asarray(w))), np.cov(x, fweights=w))
    z = x + 1j * x[::-1]
    np.testing.assert_allclose(np.asarray(nr.cov(nr.asarray(z))), np.cov(z))


@pytest.mark.parametrize("dtype", ["i8", "i4", "i2", "u1", "u4"])
def test_index_arrays_of_every_integer_dtype(dtype):
    i = R.integers(0, 30, (6, 7)).astype(dtype)
    j = R.integers(0, 20, (6, 7)).astype(dtype)
    for ii, jj in [(i, j), (i.T, j.T), (i[:, ::2], j[:, ::2])]:
        np.testing.assert_array_equal(np.asarray(nr.ravel_multi_index((nr.asarray(ii), nr.asarray(jj)), (30, 20))),
                                      np.ravel_multi_index((ii, jj), (30, 20)))
    a = R.standard_normal(600)
    np.testing.assert_array_equal(np.asarray(nr.take(nr.asarray(a), nr.asarray(i))), np.take(a, i))
    b = a.copy()
    nb = nr.asarray(a.copy())
    nb.put(nr.asarray(i), 1.5)
    b.put(i, 1.5)
    np.testing.assert_array_equal(np.asarray(nb), b)
    with pytest.raises(ValueError):
        nr.ravel_multi_index((nr.asarray(i), nr.asarray(j)), (3, 20))
