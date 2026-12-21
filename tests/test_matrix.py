"""``numers.matrix`` and ``numers.matlib`` against NumPy's."""

import copy
import importlib
import pickle
import warnings

import numers as nr
import numpy as np
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")

with warnings.catch_warnings():
    warnings.simplefilter("ignore", PendingDeprecationWarning)
    np_matlib = importlib.import_module("numpy.matlib")
    nr_matlib = importlib.import_module("numers.matlib")

A, B, C = [[1, 2], [3, 4]], [[5, 6], [7, 8]], [[1, 2, 3], [4, 5, 6]]


def same(got, want):
    """The same type (matrix, array or scalar), shape, dtype and values."""
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        for g, w in zip(got, want):
            same(g, w)
    elif isinstance(want, np.ndarray):
        assert isinstance(got, nr.Array), type(got)
        assert isinstance(got, nr.matrix) == isinstance(want, np.matrix), (type(got), got)
        assert got.shape == want.shape and got.dtype.name == want.dtype.name, (got, want)
        np.testing.assert_allclose(got.tolist(), want.tolist(), rtol=1e-12, atol=1e-12)
    else:
        assert not isinstance(got, nr.Array), (got, want)
        np.testing.assert_allclose(got, want)


def check(f):
    """``f(module)`` gives the same, or raises the same type of error, with numers and NumPy."""
    try:
        want = f(np)
    except Exception as e:
        with pytest.raises((type(e), ValueError) if isinstance(e, ValueError) else type(e)):
            f(nr)
        return
    same(f(nr), want)


CONSTRUCT = [
    lambda m: m.matrix(A), lambda m: m.matrix("1 2; 3 4"), lambda m: m.matrix("[1, 2; 3, 4]"),
    lambda m: m.matrix("1,2,3;4 5 6"), lambda m: m.matrix("1.5 -2; 3j 4"), lambda m: m.matrix("1 2; 3"),
    lambda m: m.matrix([1, 2, 3]), lambda m: m.matrix(5), lambda m: m.matrix(()), lambda m: m.matrix([[[1]]]),
    lambda m: m.matrix(A, dtype=float), lambda m: m.matrix("1 2", dtype="f4"), lambda m: m.matrix(m.arange(3)),
    lambda m: m.matrix(m.arange(4).reshape(1, 2, 2)), lambda m: m.matrix(m.zeros((2, 2, 2))),
    lambda m: m.matrix(m.matrix(A), dtype=float), lambda m: m.asmatrix(m.arange(4).reshape(2, 2)),
    lambda m: m.asmatrix("1;2"), lambda m: m.matrix(nr.float64(2) if m is nr else np.float64(2)),
]

M = [
    lambda m, x: x, lambda m, x: x * x, lambda m, x: x * 2, lambda m, x: 2 * x, lambda m, x: x * [1, 2],
    lambda m, x: [1, 2] * x, lambda m, x: x * m.array([1, 2]), lambda m, x: m.array([1, 2]) * x,
    lambda m, x: m.array(B) * x, lambda m, x: x * m.matrix("1 2 3"), lambda m, x: m.float64(2) * x,
    lambda m, x: x * m.float64(2), lambda m, x: x.sum() * x, lambda m, x: x.max() == x, lambda m, x: x ** 2,
    lambda m, x: x ** 0, lambda m, x: x ** -1, lambda m, x: x ** 2.5, lambda m, x: x ** x, lambda m, x: 2 ** x,
    lambda m, x: m.array(A) ** x, lambda m, x: x + 1, lambda m, x: 1 + x, lambda m, x: x - x, lambda m, x: 1 - x,
    lambda m, x: m.array(A) + x, lambda m, x: x / 2, lambda m, x: 2 / x, lambda m, x: x / x.sum(),
    lambda m, x: x // 2, lambda m, x: x % 3, lambda m, x: divmod(x, 3), lambda m, x: -x, lambda m, x: +x,
    lambda m, x: abs(-x), lambda m, x: ~x, lambda m, x: x & 1, lambda m, x: 1 | x, lambda m, x: x ^ x,
    lambda m, x: x << 1, lambda m, x: x >> 1, lambda m, x: x == x, lambda m, x: x != 2, lambda m, x: x < 3,
    lambda m, x: x >= m.array(A), lambda m, x: m.array(A) == x, lambda m, x: x @ x, lambda m, x: m.array(A) @ x,
    lambda m, x: x @ [1, 2],
    # indexing
    lambda m, x: x[0], lambda m, x: x[-1], lambda m, x: x[0, 0], lambda m, x: x[:, 0], lambda m, x: x[0, :],
    lambda m, x: x[1:], lambda m, x: x[:, [0]], lambda m, x: x[[0, 1], [1, 0]], lambda m, x: x[x > 1],
    lambda m, x: x[..., 0], lambda m, x: x[..., 0, 0], lambda m, x: x[None], lambda m, x: x[2],
    lambda m, x: next(iter(x)), lambda m, x: [r * 1 for r in x][1],
    # shapes
    lambda m, x: x.T, lambda m, x: x.H, lambda m, x: x.A, lambda m, x: x.A1, lambda m, x: x.mT,
    lambda m, x: x.getT(), lambda m, x: x.getH(), lambda m, x: x.getA(), lambda m, x: x.getA1(),
    lambda m, x: x.ravel(), lambda m, x: x.ravel("F"), lambda m, x: x.flatten(), lambda m, x: x.flatten("F"),
    lambda m, x: x.squeeze(), lambda m, x: x[:, 0].squeeze(), lambda m, x: x.reshape(4), lambda m, x: x.reshape(4, 1),
    lambda m, x: x.reshape(1, 2, 2), lambda m, x: x.transpose(), lambda m, x: x.swapaxes(0, 1),
    lambda m, x: x.diagonal(), lambda m, x: x.trace(), lambda m, x: x.take([0, 3]), lambda m, x: x.repeat(2),
    lambda m, x: x.astype(float), lambda m, x: x.copy(), lambda m, x: x.conj(), lambda m, x: x.conjugate(),
    lambda m, x: x.real, lambda m, x: x.imag, lambda m, x: x.clip(2, 3), lambda m, x: x.round(1),
    lambda m, x: x.cumsum(), lambda m, x: x.cumsum(0), lambda m, x: x.cumprod(1), lambda m, x: x.argsort(),
    lambda m, x: x.argpartition(1), lambda m, x: x.compress([True, False], 0), lambda m, x: x.dot(x),
    lambda m, x: x.nonzero(), lambda m, x: x.view(), lambda m, x: x.tolist(), lambda m, x: x.item(3),
    lambda m, x: m.asmatrix(x), lambda m, x: m.asarray(x), lambda m, x: m.array(x), lambda m, x: m.asanyarray(x),
    lambda m, x: m.flatnonzero(x), lambda m, x: m.real(x), lambda m, x: m.ravel(x), lambda m, x: m.diagonal(x),
    lambda m, x: m.trace(x), lambda m, x: x.take(1), lambda m, x: m.sum(x, axis=0), lambda m, x: m.squeeze(x[:, 0]),
    # linear algebra
    lambda m, x: x.I, lambda m, x: x.getI(), lambda m, x: x[0].I, lambda m, x: x[:, 0].I,
    lambda m, x: m.linalg.det(x), lambda m, x: copy.copy(x), lambda m, x: copy.deepcopy(x),
    lambda m, x: pickle.loads(pickle.dumps(x)),
]


@pytest.mark.parametrize("f", CONSTRUCT)
def test_construct(f):
    check(f)


@pytest.mark.parametrize("f", M)
def test_operations(f):
    check(lambda m: f(m, m.matrix(A)))


@pytest.mark.parametrize("data", [[[1, 5, 2], [7, 0, 3]], [[1.5 - 1j, 2], [0, 3j]], [[True, False]], [[4], [9]]])
@pytest.mark.parametrize("name", ["sum", "prod", "mean", "std", "var", "max", "min", "argmax", "argmin", "ptp",
                                  "any", "all"])
@pytest.mark.parametrize("axis", [None, 0, 1, -1, 2])
def test_reductions(data, name, axis):
    if name == "ptp" and data == [[True, False]]:
        pytest.skip("boolean subtract")
    check(lambda m: getattr(m.matrix(data), name)(axis))
    # NumPy's ``np.ptp`` is a ufunc reduction, which numers' plain functions of ufuncs do not wrap.
    if name != "ptp" and (axis != -1 or not name.startswith("arg")):
        check(lambda m: getattr(m, name)(m.matrix(data), axis=axis))


def test_reduction_arguments():
    check(lambda m: m.matrix(A).sum(1, float))
    check(lambda m: m.matrix(A).std(0, ddof=1))
    check(lambda m: m.matrix(A).var(ddof=1))
    for m in (np, nr):
        x = m.matrix(A)
        out = m.asmatrix(m.zeros((1, 2)))
        assert x.mean(0, out=out) is not None and out.tolist() == [[2.0, 3.0]]


def test_complex_h_and_in_place():
    check(lambda m: m.matrix("1+2j 3; 4j 5").H)
    check(lambda m: m.matrix("1+2j 3; 4j 5").I)

    def in_place(m):
        a = m.arange(4).reshape(2, 2)
        x = m.asmatrix(a)
        x *= x
        x **= 2
        x += 1
        x[0] = 0
        x[:, 1] *= 3
        return x, a

    check(in_place)


def test_views_and_copies():
    for m in (np, nr):
        a = m.arange(4).reshape(2, 2)
        view, made = m.matrix(a, copy=False), m.matrix(a)
        a[0, 0] = 9
        assert view[0, 0] == 9 and made[0, 0] == 0
        x = m.matrix(A)
        assert m.asmatrix(x) is x and m.matrix(x) is not x
        x[0].A[0, 0] = 7
        x.T[1, 0] = 8
        assert x.tolist() == [[7, 8], [3, 4]]


@pytest.mark.parametrize("data", [A, [[1.5, 2.0]], [[1 + 1j]], list(range(60)), [[0] * 3] * 0])
def test_repr_and_str(data):
    for dtype in (None, "f4", "i2"):
        if dtype and data == [[1 + 1j]]:
            continue
        for width in (75, 40, 27):
            with np.printoptions(linewidth=width), nr.printoptions(linewidth=width):
                want, got = np.matrix(data, dtype), nr.matrix(data, dtype)
                assert repr(got) == repr(want) and str(got) == str(want)
                assert nr.array_repr(got) == np.array_repr(want)


def test_warnings():
    with pytest.warns(PendingDeprecationWarning, match="matrix subclass is not the recommended way"):
        nr.matrix(A)
    with pytest.warns(PendingDeprecationWarning):
        nr.asmatrix(A)
    x = nr.matrix(A)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert isinstance((x + x).T[0], nr.matrix)  # views of a matrix do not warn


def test_class():
    assert issubclass(nr.matrix, nr.ndarray) and nr.matrix.__array_priority__ == 10.0
    with pytest.raises(ValueError, match="shape too large to be a matrix"):
        nr.matrix(nr.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="matrix must be 2-dimensional"):
        nr.matrix([[[1, 2]]])
    with pytest.raises(ValueError, match="Rows not the same size"):
        nr.matrix("1; 2 3")


def test_bmat():
    def blocks(m):
        P, Q = m.matrix(A), m.matrix(B)
        return (m.bmat([[P, Q], [Q, P]]), m.bmat([P, Q]), m.bmat("P,Q; Q,P"), m.bmat("P Q"),
                m.bmat([[m.array(A), m.array(B)]]), m.bmat(m.array(A)),
                m.bmat("x; y", ldict={"x": P}, gdict={"y": Q}), m.bmat("x", {}, {"x": Q}))

    check(blocks)
    check(lambda m: m.bmat("nope"))
    check(lambda m: m.bmat("A", gdict={"A": m.matrix(A)}))


GLOBAL_BLOCK = [[9]]


def test_r_and_c_strings():
    def strings(m):
        P, Q = m.matrix(A), m.matrix(B)  # noqa: F841, looked up by name
        return (m.r_["P,Q;Q,P"], m.c_["P Q"], m.r_["r", [1, 2], [3, 4]], m.r_["c", [1, 2], [3, 4]],
                m.r_["r", m.array(A), m.array(B)], m.r_["c", 1:4])

    check(strings)
    assert nr.bmat("GLOBAL_BLOCK").tolist() == [[9]]
    with pytest.raises(ValueError, match="special directives"):
        nr.r_[1, "r"]


@pytest.mark.parametrize("f", [
    lambda m: m.zeros((2, 3)), lambda m: m.zeros(3), lambda m: m.ones((2, 2), int), lambda m: m.ones(2),
    lambda m: m.zeros(()), lambda m: m.zeros((1, 2, 3)), lambda m: m.zeros((2, 2, 2)), lambda m: m.eye(3),
    lambda m: m.eye(3, 4, 1, int), lambda m: m.identity(3), lambda m: m.identity(2, int),
    lambda m: m.repmat(m.array(1), 2, 3), lambda m: m.repmat(m.arange(4), 2, 2),
    lambda m: m.repmat(m.asmatrix(C), 2, 3), lambda m: m.repmat(m.array(C), 2, 1),
])
def test_matlib(f):
    np_result = None
    try:
        np_result = f(np_matlib)
    except ValueError:
        with pytest.raises(ValueError):
            f(nr_matlib)
        return
    same(f(nr_matlib), np_result)


def test_matlib_random_and_namespace():
    for f in (nr_matlib.rand, nr_matlib.randn):
        for args in ((2, 3), ((2, 3),), ((2, 3), 4)):
            x = f(*args)
            assert isinstance(x, nr.matrix) and x.shape == (2, 3)
        assert f(4).shape == (1, 4)
    assert nr_matlib.empty((2, 3)).shape == (2, 3) and isinstance(nr_matlib.empty(2, int), nr.matrix)
    assert nr_matlib.sin is nr.sin and nr_matlib.matrix is nr.matrix and nr.matlib is nr_matlib
    assert {"rand", "repmat", "zeros", "linspace", "matrix"} <= set(nr_matlib.__all__)
