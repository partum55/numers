"""Decompositions from the size on where they work in blocks and share them between threads, against what defines them."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")

SIZES = [100, 191, 192, 300]


def matrix(n, dtype, m=None):
    r = np.random.default_rng([n, m or 0])
    a = r.normal(size=(m or n, n))
    if np.dtype(dtype).kind == "c":
        a = a + 1j * r.normal(size=a.shape)
    return a.astype(dtype)


def near(a, b, dtype, scale=1.0):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, rtol=0, atol=scale * 5000 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", ["f8", "f4", "c16"])
@pytest.mark.parametrize("n", SIZES)
def test_square(n, dtype):
    a = matrix(n, dtype)
    a = a + 3 * np.sqrt(n) * np.eye(n, dtype=dtype)  # well conditioned
    x, one = nr.asarray(a), np.eye(n)
    inverse = nr.linalg.inv(x)
    assert inverse.dtype == a.dtype
    near(np.asarray(inverse) @ a, one, dtype)
    b = matrix(3, dtype, n)
    near(a @ np.asarray(nr.linalg.solve(x, nr.asarray(b))), b, dtype)
    near(a @ np.asarray(nr.linalg.solve(x, nr.asarray(b[:, 0]))), b[:, 0], dtype)
    sign, log = np.linalg.slogdet(a.astype("c16" if a.dtype.kind == "c" else "f8"))
    got = nr.linalg.slogdet(x)
    np.testing.assert_allclose(got[0], sign, atol=1e-3)
    np.testing.assert_allclose(got[1], log, rtol=1e-5)
    h = a @ a.conj().T / n + np.eye(n, dtype=dtype)
    low = np.asarray(nr.linalg.cholesky(nr.asarray(h)))
    near(low @ low.conj().T, h, dtype, 20)
    assert not np.triu(low, 1).any()
    values, vectors = map(np.asarray, nr.linalg.eigh(nr.asarray(h)))
    near((vectors * values) @ vectors.conj().T, h, dtype, 30)
    near(vectors.conj().T @ vectors, one, dtype)
    assert (np.diff(values) >= 0).all()
    near(nr.linalg.eigvalsh(nr.asarray(h)), values, dtype, 30)


@pytest.mark.parametrize("dtype", ["f8", "c16"])
@pytest.mark.parametrize(("m", "n"), [(400, 400), (500, 200), (200, 500), (257, 256)])
def test_qr(m, n, dtype):
    a = matrix(n, dtype, m)
    q, r = map(np.asarray, nr.linalg.qr(nr.asarray(a)))
    near(q @ r, a, dtype)
    near(q.conj().T @ q, np.eye(min(m, n)), dtype)
    assert not np.tril(r, -1).any()
    near(nr.linalg.qr(nr.asarray(a), mode="r"), r, dtype)
    q, r = map(np.asarray, nr.linalg.qr(nr.asarray(a), mode="complete"))
    near(q @ r, a, dtype)
    near(q.conj().T @ q, np.eye(m), dtype)


def test_singular_and_indefinite():
    a = np.ones((300, 300))
    with pytest.raises(nr.linalg.LinAlgError, match="Singular matrix"):
        nr.linalg.inv(nr.zeros((300, 300)))
    with pytest.raises(nr.linalg.LinAlgError, match="Singular matrix"):
        nr.linalg.solve(nr.zeros((300, 300)), nr.asarray(a))
    assert nr.linalg.det(nr.asarray(a)) == 0.0
    a = 300.0 * np.eye(300) + 1
    a[299, 299] = -1.0
    with pytest.raises(nr.linalg.LinAlgError, match="Matrix is not positive definite"):
        nr.linalg.cholesky(nr.asarray(a))


@pytest.mark.parametrize("dtype", ["f8", "f4", "c16"])
def test_products(dtype):
    for shape in [(317, 200, 411), (1, 1000, 300), (300, 1000, 1), (900, 3, 900)]:
        a, b = matrix(shape[1], dtype, shape[0]), matrix(shape[2], dtype, shape[1])
        want = a.astype("c16") @ b.astype("c16")
        for x, y in ((a, b), (np.asfortranarray(a), b), (a, np.asfortranarray(b))):
            near(nr.matmul(nr.asarray(x), nr.asarray(y)), want, dtype, 10)
    for n in (1000, 200_000):
        x, y = matrix(n, dtype, 1)[0] / n, matrix(n, dtype, 2)[1]
        for f in ("matmul", "dot", "vdot", "vecdot"):
            got = getattr(nr, f)(nr.asarray(x), nr.asarray(y))
            near(got, getattr(np, f)(x, y), dtype)
