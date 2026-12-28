"""Products and numers.linalg (expected values checked against NumPy 2.x)."""

import numers as nr
import numpy as np
import pytest

LA = nr.linalg


def A():
    return nr.array([[4.0, 1.0], [1.0, 3.0]])


def test_products():
    assert nr.dot([1, 2], [3, 4]) == 11 and nr.dot(A(), [1, 1]).tolist() == [5.0, 4.0]
    assert nr.vdot([1j, 2], [1, 1j]) == 1j and nr.inner([[1, 2]], [[3, 4]]).tolist() == [[11]]
    assert nr.outer([1, 2], [3, 4]).tolist() == [[3, 4], [6, 8]] and nr.kron([1, 2], [1, 10]).tolist() == [1, 10, 2, 20]
    assert nr.matvec(A(), [1, 0]).tolist() == [4.0, 1.0] and nr.vecmat([1, 0], A()).tolist() == [4.0, 1.0]
    assert nr.vecdot([[1, 2]], [[3, 4]]).tolist() == [11] and nr.cross([1, 0, 0], [0, 1, 0]).tolist() == [0, 0, 1]
    assert nr.tensordot(nr.ones((2, 3)), nr.ones((3, 2)), 1).tolist() == [[3.0, 3.0], [3.0, 3.0]]
    assert nr.tensordot(nr.ones((2, 3, 4)), nr.ones((3, 4, 2))).tolist() == [[12.0, 12.0], [12.0, 12.0]]
    t = nr.tensordot(nr.ones((2, 3)), nr.ones((2, 3)), axes=([0, 1], [0, 1]))
    assert isinstance(t, nr.Array) and float(t) == 6.0
    assert nr.einsum("ij,j->i", A(), [1, 2]).tolist() == [6.0, 7.0] and nr.einsum("ii", A()) == 7.0
    assert nr.einsum("ij->ji", A()).tolist() == [[4.0, 1.0], [1.0, 3.0]]
    path, report = nr.einsum_path("ij,jk,kl->il", nr.ones((2, 3)), nr.ones((3, 4)), nr.ones((4, 5)))
    assert path == ["einsum_path", (1, 2), (0, 1)] and isinstance(report, str)


def test_linalg():
    assert LA.solve(A(), [1, 2]).tolist() == pytest.approx([0.09090909090909091, 0.6363636363636364])
    assert LA.inv(A()).ravel().tolist() == pytest.approx([3 / 11, -1 / 11, -1 / 11, 4 / 11])
    assert LA.det(A()) == pytest.approx(11.0)
    sign, logdet = LA.slogdet(A())
    assert sign == 1.0 and logdet == pytest.approx(2.3978952727983707)
    L = LA.cholesky(A())
    assert (L @ L.T).ravel().tolist() == pytest.approx([4.0, 1.0, 1.0, 3.0])
    q, r = LA.qr(A())
    assert (q @ r).ravel().tolist() == pytest.approx([4.0, 1.0, 1.0, 3.0])
    assert LA.svd(A(), compute_uv=False).tolist() == pytest.approx([4.618033988749895, 2.381966011250105])
    u, _s, vh = LA.svd(A())
    assert u.shape == vh.shape == (2, 2)
    assert LA.eigvalsh(A()).tolist() == pytest.approx([2.381966011250105, 4.618033988749895])
    assert LA.eigh(A()).eigenvalues.tolist() == pytest.approx([2.381966011250105, 4.618033988749895])
    values = LA.eig(A()).eigenvalues
    assert values.dtype == nr.complex128 and not values.imag.any()
    assert sorted(values.real.tolist()) == pytest.approx([2.381966011250105, 4.618033988749895])
    assert LA.pinv(A()).ravel().tolist() == pytest.approx([3 / 11, -1 / 11, -1 / 11, 4 / 11])
    x, _res, rank, _s = LA.lstsq(A(), [1, 2])
    assert rank == 2 and x.tolist() == pytest.approx([0.09090909090909091, 0.6363636363636364])
    assert LA.norm([3, 4]) == 5.0 and LA.norm(A()) == pytest.approx(5.196152422706632)
    assert LA.norm(A(), "nuc") == pytest.approx(7.0) and LA.norm(A(), nr.inf) == 5.0
    assert LA.norm(A(), axis=1).tolist() == pytest.approx([4.123105625617661, 3.1622776601683795])
    assert LA.vector_norm([3, 4], ord=1) == 7.0 and LA.matrix_norm(A(), ord=1) == 5.0
    assert LA.cond(A()) == pytest.approx(1.938748901931751)
    assert LA.matrix_power(A(), 2).tolist() == [[17.0, 7.0], [7.0, 10.0]] and LA.matrix_rank(A()) == 2
    assert LA.multi_dot([A(), A(), [1, 1]]).tolist() == [24.0, 17.0]
    assert LA.tensorinv(nr.eye(4).reshape(4, 2, 2), 1).shape == (2, 2, 4)
    with pytest.raises(LA.LinAlgError, match="Singular matrix"):
        LA.inv(nr.zeros((2, 2)))


@pytest.mark.parametrize("d", [1e-17, 1e-200])
def test_small_pivots_are_not_singular(d):
    for call in (
        lambda lib: lib.linalg.solve(lib.asarray([[1.0, 0.0], [0.0, d]]), lib.asarray([1.0, d])),
        lambda lib: lib.linalg.inv(lib.asarray([[1.0, 0.0], [0.0, d]])),
        lambda lib: lib.linalg.cholesky(lib.asarray([[1.0, 0.0], [0.0, d]])),
    ):
        np.testing.assert_allclose(np.asarray(call(nr)), call(np), rtol=1e-15)


def test_an_ill_conditioned_system_is_solved():
    h = 1.0 / (1 + np.add.outer(np.arange(14), np.arange(14)))
    x = np.asarray(LA.solve(nr.asarray(h), nr.ones(14)))
    np.testing.assert_allclose(h @ x, 1.0, atol=1e-4)


SINGULAR = [np.arange(k * k).reshape(k, k) + start for k in range(3, 7) for start in (0, 1)]
SINGULAR += [np.zeros((3, 3)), np.ones((3, 3)), np.array([[1, 2], [2, 4]]), np.array([[0.1, 0.2], [0.3, 0.6]])]
SINGULAR += [a * 1j for a in SINGULAR[:4]]


@pytest.mark.parametrize("a", SINGULAR, ids=lambda a: f"{a.dtype}-{len(a)}-{a[0, -1]}")
def test_singular_where_numpy_says_so(a):
    # What NumPy says on OpenBLAS; on another BLAS rounding may leave it a tiny pivot and no error.
    with pytest.raises(nr.linalg.LinAlgError, match="Singular matrix"):
        nr.linalg.inv(nr.asarray(a.tolist()))


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("n", [1, 7, 31, 32, 33, 100, 20000])
def test_products_and_norms_of_complex_vectors(dtype, n):
    rng = np.random.default_rng(n)
    x, y = ((rng.normal(size=n) + 1j * rng.normal(size=n)).astype(dtype) for _ in range(2))
    a, b, eps = nr.array(x), nr.array(y), float(np.finfo(dtype).eps) * 8
    size = np.linalg.norm(x) * np.linalg.norm(y)
    wide = x.astype("clongdouble"), y.astype("clongdouble")
    for got in (a @ b, nr.dot(a, b), nr.inner(a, b), a[::-1] @ b[::-1]):
        assert abs(complex(got) - complex((wide[0] * wide[1]).sum())) <= eps * size
    for got in (nr.vdot(a, b), nr.vecdot(a, b), nr.vecdot(nr.stack([a, b]), b)[0]):
        assert abs(complex(got) - complex((wide[0].conj() * wide[1]).sum())) <= eps * size
    for f in (nr.linalg.norm, nr.linalg.vector_norm):
        got = f(a)
        assert got.dtype == np.linalg.norm(x).dtype and got == pytest.approx(np.linalg.norm(x), rel=eps)


@pytest.mark.parametrize("dtype", ["f2", "f4", "f8", "c8", "c16", "i4", "?"])
@pytest.mark.parametrize("special", [None, np.nan, np.inf, 0.0])
def test_norms_of_every_order(dtype, special):
    a = np.random.default_rng(3).normal(size=(6, 40, 50)) * 3
    if special is not None and dtype[0] in "fc":
        a[1, 2, 3] = a[2, :, 4] = special
        a[3] = special
    if dtype[0] == "c":
        a = np.stack([a, a[::-1]], axis=-1).view(complex)[..., 0]  # `1j * inf` would have a NaN
    a = a.astype(dtype)
    b = nr.asarray(a)
    if dtype == "f2":  # NumPy adds in float16, which overflows, and we in float32
        a = a.astype("f4")

    def same(got, want):
        want = np.asarray(want, dtype if dtype == "f2" else None)
        assert got.dtype == want.dtype and got.shape == want.shape
        np.testing.assert_allclose(np.asarray(got), want, rtol={"e": 1e-2, "f": 2e-5}.get(want.dtype.char, 1e-12))

    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        for keepdims in (False, True):
            for order in (0, 1, 2, 3, 0.5, -1, -2, np.inf, -np.inf):
                same(nr.linalg.norm(b[1, 2], order, keepdims=keepdims), np.linalg.norm(a[1, 2], order, keepdims=keepdims))
                for axis in (0, -1, (0, 2), None):
                    got, want = (x.linalg.vector_norm(y, ord=order, axis=axis, keepdims=keepdims) for x, y in ((nr, b), (np, a)))
                    same(got, want)
            for order in (1, -1, np.inf, -np.inf, "fro"):
                same(nr.linalg.norm(b, order, (2, 0), keepdims), np.linalg.norm(a, order, (2, 0), keepdims))
                same(nr.linalg.norm(b[1].T, order), np.linalg.norm(a[1].T, order))
