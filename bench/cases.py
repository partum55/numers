"""What bench/readme.py times: every public function numers shares with NumPy, one case each.

A case calls ``fn(L, *inputs)`` where ``L`` is ``numpy`` or ``numers``. ``make(rng, n)`` builds NumPy inputs
of about ``n`` elements; numers gets ``numers.asarray`` of each array, a view of the same memory, so both
libraries read the same bytes. A case with ``per_lib`` builds its own inputs for each library instead
(random generators). ``SKIPPED`` lists what is not timed, and why; ``coverage()`` checks that every
shared name is either timed or skipped.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy

N = [100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000]  # elements
MAT = [100, 1_024, 10_000, 99_856, 1_000_000]  # square matrices of side 10, 32, 100, 316 and 1000
PY = [n for n in N if n <= 100_000]  # a Python call per element: stop at 100k
LIST = [n for n in N if n <= 1_000_000]  # Python lists of floats


@dataclass
class Case:
    name: str
    fn: Callable
    make: Callable = None  # (rng, n) -> list of NumPy inputs
    sizes: list = field(default_factory=lambda: N)
    group: str = "function"
    check: str = "close"  # how bench/readme.py compares the result with NumPy's, see check() there
    per_lib: Callable = None  # (L, n) -> inputs for library L, built fresh for the check and for the timing
    reset: Callable = None  # (L) -> None, before the check call (seeds the legacy random state)
    note: str = ""


def side(n):
    return max(2, round(math.sqrt(n)))


# Inputs. Floats are in [0.05, 0.95) unless said otherwise, so every function is in its domain.
def U(r, n):
    return r.random(n) * 0.9 + 0.05


def S(r, n):
    return r.random(n) * 4 - 2


def Un(r, n):  # with 1% NaN
    a = U(r, n)
    a[r.random(n) < 0.01] = numpy.nan
    return a


def C(r, n):
    return U(r, n) + 1j * U(r, n)


def I(r, n, hi=100):
    return r.integers(0, hi, n)


def B(r, n):
    return r.random(n) > 0.5


def M(r, n):
    s = side(n)
    return r.random((s, s)) * 0.9 + 0.05


def SPD(r, n):  # symmetric, positive definite, well conditioned
    s = side(n)
    m = r.random((s, s))
    return m @ m.T / s + numpy.eye(s)


def V(r, n):  # a vector of side(n) elements: outer products and grids of n elements
    return U(r, side(n))


CASES = []


def case(name, fn, make=None, **kw):
    CASES.append(Case(name, fn, make, **kw))


def one(gen):
    return lambda r, n: [gen(r, n)]


def two(gen):
    return lambda r, n: [gen(r, n), gen(r, n)]


# ---------------------------------------------------------------- ufuncs
INT_UFUNCS = {"bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_count", "invert", "gcd", "lcm", "left_shift",
              "right_shift"}
BOOL_UFUNCS = {"logical_and", "logical_or", "logical_xor", "logical_not"}
OWN_INPUTS = {"isnat", "ldexp", "matvec", "vecmat"}  # ufuncs that take no float arrays alike: timed with their own cases


def ufunc_inputs(name, nin):
    if name in INT_UFUNCS:
        if name in ("left_shift", "right_shift"):
            return lambda r, n: [r.integers(0, 1 << 20, n), r.integers(0, 8, n)]
        return lambda r, n: [r.integers(1, 1 << 20, n) for _ in range(nin)]
    if name in BOOL_UFUNCS:
        return lambda r, n: [B(r, n) for _ in range(nin)]
    if name == "arccosh":
        return lambda r, n: [1 + 10 * U(r, n)]
    if name in ("sign", "absolute", "fabs", "negative", "positive", "signbit", "ceil", "floor", "trunc", "rint",
                "square", "cbrt", "copysign", "heaviside"):
        return lambda r, n: [S(r, n) for _ in range(nin)]
    return lambda r, n: [U(r, n) for _ in range(nin)]


def add_ufuncs(names, nin):
    for name in names:
        args = ", ".join("ab"[:nin[name]])
        case(f"np.{name}({args})", lambda L, *a, _n=name: getattr(L, _n)(*a), ufunc_inputs(name, nin[name]),
             group="ufunc")


# ---------------------------------------------------------------- operators and indexing on Array
case("a + b", lambda L, a, b: a + b, two(U), group="operator")
case("a - b", lambda L, a, b: a - b, two(U), group="operator")
case("a * b", lambda L, a, b: a * b, two(U), group="operator")
case("a / b", lambda L, a, b: a / b, two(U), group="operator")
case("a ** 2", lambda L, a: a**2, one(U), group="operator")
case("a + 1.0", lambda L, a: a + 1.0, one(U), group="operator")
case("-a", lambda L, a: -a, one(U), group="operator")
case("a > 0.5", lambda L, a: a > 0.5, one(U), group="operator")
case("a == b", lambda L, a, b: a == b, two(U), group="operator")
# A bool operand is cast to the dtype of the other one, and its zeros make whole blocks of zeros.
case("m * a", lambda L, m, a: m * a, lambda r, n: [B(r, n), U(r, n)], group="operator")
case("a * m", lambda L, a, m: a * m, lambda r, n: [U(r, n), B(r, n)], group="operator")
case("a + m", lambda L, a, m: a + m, lambda r, n: [U(r, n), B(r, n)], group="operator")
case("a - m", lambda L, a, m: a - m, lambda r, n: [U(r, n), B(r, n)], group="operator")
case("f * m", lambda L, f, m: f * m, lambda r, n: [U(r, n).astype("f4"), B(r, n)], group="operator")
case("i * m", lambda L, i, m: i * m, lambda r, n: [I(r, n), B(r, n)], group="operator")
case("i + m", lambda L, i, m: i + m, lambda r, n: [I(r, n), B(r, n)], group="operator")
case("a[a > 0.5]", lambda L, a: a[a > 0.5], one(U), group="operator")
case("a[m] = 0", lambda L, a, m: a.__setitem__(m, 0.0) or a, lambda r, n: [U(r, n), B(r, n)], group="operator",
     note="the same mask every time, so the result does not change between calls")
case("a[idx]", lambda L, a, i: a[i], lambda r, n: [U(r, n), r.integers(0, n, n)], group="operator")
case("a[::2]", lambda L, a: a[::2], one(U), group="operator")
case("a[i]", lambda L, a: a[7], one(U), group="operator")
case("a @ b", lambda L, a, b: a @ b, two(M), sizes=MAT, group="operator", check="linalg")

# ---------------------------------------------------------------- operators on scalars: what loops over elements do
def _scalars(t, *values):
    return lambda L, n: [getattr(L, t)(v) for v in values]


for _t, _x, _y in [("float64", 1.5, 2.5), ("float32", 1.5, 2.5), ("int64", 7, 3)]:
    for _op, _f in [("+", lambda L, x, y: x + y), ("*", lambda L, x, y: x * y), ("/", lambda L, x, y: x / y), ("<", lambda L, x, y: x < y)]:
        case(f"x {_op} y ({_t})", _f, per_lib=_scalars(_t, _x, _y), sizes=[1], group="scalar")
case("2.0 * x (float64)", lambda L, x: 2.0 * x, per_lib=_scalars("float64", 1.5), sizes=[1], group="scalar")
case("x ** 2 (float64)", lambda L, x: x**2, per_lib=_scalars("float64", 1.5), sizes=[1], group="scalar")
case("x == y (float64)", lambda L, x, y: x == y, per_lib=_scalars("float64", 1.5, 2.5), sizes=[1], group="scalar")
case("-x (float64)", lambda L, x: -x, per_lib=_scalars("float64", 1.5), sizes=[1], group="scalar")

# ---------------------------------------------------------------- Array methods
METHODS = {
    "all": ("a.all()", lambda L, a: a.all(), lambda r, n: [numpy.ones(n, bool)]),
    "any": ("a.any()", lambda L, a: a.any(), lambda r, n: [numpy.zeros(n, bool)]),
    "argmax": ("a.argmax()", lambda L, a: a.argmax(), one(U)),
    "argmin": ("a.argmin()", lambda L, a: a.argmin(), one(U)),
    "argpartition": ("a.argpartition(k)", lambda L, a: a.argpartition(a.size // 2), one(U)),
    "argsort": ("a.argsort()", lambda L, a: a.argsort(), one(U)),
    "astype": ("a.astype(float32)", lambda L, a: a.astype(L.float32), one(U)),
    "choose": ("i.choose(choices)", lambda L, i, x, y, z: i.choose([x, y, z]), lambda r, n: [I(r, n, 3), U(r, n), U(r, n), U(r, n)]),
    "clip": ("a.clip(0.2, 0.8)", lambda L, a: a.clip(0.2, 0.8), one(U)),
    "compress": ("a.compress(m)", lambda L, a, m: a.compress(m), lambda r, n: [U(r, n), B(r, n)]),
    "conj": ("z.conj()", lambda L, z: z.conj(), one(C)),
    "conjugate": ("z.conjugate()", lambda L, z: z.conjugate(), one(C)),
    "copy": ("a.copy()", lambda L, a: a.copy(), one(U)),
    "cumprod": ("a.cumprod()", lambda L, a: a.cumprod(), lambda r, n: [1 + (U(r, n) - 0.5) * 1e-6]),
    "cumsum": ("a.cumsum()", lambda L, a: a.cumsum(), one(U)),
    "diagonal": ("A.diagonal()", lambda L, a: a.diagonal(), one(M)),
    "dot": ("a.dot(b)", lambda L, a, b: a.dot(b), two(U)),
    "fill": ("a.fill(0)", lambda L, a: a.fill(0.0) or a, one(U)),
    "flatten": ("A.flatten()", lambda L, a: a.flatten(), one(M)),
    "item": ("a.item(0)", lambda L, a: a.item(0), one(U)),
    "max": ("a.max()", lambda L, a: a.max(), one(U)),
    "mean": ("a.mean()", lambda L, a: a.mean(), one(U)),
    "min": ("a.min()", lambda L, a: a.min(), one(U)),
    "nonzero": ("m.nonzero()", lambda L, m: m.nonzero(), one(B)),
    "partition": ("a.copy().partition(k)", lambda L, a: _inplace(a.copy(), lambda x: x.partition(x.size // 2)), one(U)),
    "prod": ("a.prod()", lambda L, a: a.prod(), lambda r, n: [1 + (U(r, n) - 0.5) * 1e-6]),
    "put": ("a.put(idx, 0)", lambda L, a, i: a.put(i, 0.0) or a, lambda r, n: [U(r, n), numpy.arange(0, n, 10)]),
    "ravel": ("A.ravel()", lambda L, a: a.ravel(), one(M)),
    "repeat": ("a.repeat(2)", lambda L, a: a.repeat(2), one(U)),
    "reshape": ("a.reshape(-1, 10)", lambda L, a: a.reshape(-1, 10), one(U)),
    "round": ("a.round(2)", lambda L, a: a.round(2), one(S)),
    "searchsorted": ("s.searchsorted(v)", lambda L, s, v: s.searchsorted(v), lambda r, n: [numpy.sort(U(r, n)), U(r, n)]),
    "sort": ("a.copy().sort()", lambda L, a: _inplace(a.copy(), lambda x: x.sort()), one(U)),
    "squeeze": ("a.squeeze()", lambda L, a: a.squeeze(), lambda r, n: [U(r, n).reshape(1, n)]),
    "std": ("a.std()", lambda L, a: a.std(), one(U)),
    "sum": ("a.sum()", lambda L, a: a.sum(), one(U)),
    "swapaxes": ("A.swapaxes(0, 1)", lambda L, a: a.swapaxes(0, 1), one(M)),
    "take": ("a.take(idx)", lambda L, a, i: a.take(i), lambda r, n: [U(r, n), r.integers(0, n, n)]),
    "tobytes": ("a.tobytes()", lambda L, a: a.tobytes(), one(U)),
    "tolist": ("a.tolist()", lambda L, a: a.tolist(), one(U), LIST),
    "trace": ("A.trace()", lambda L, a: a.trace(), one(M)),
    "transpose": ("A.transpose()", lambda L, a: a.transpose(), one(M)),
    "var": ("a.var()", lambda L, a: a.var(), one(U)),
    "view": ("a.view(int64)", lambda L, a: a.view(L.int64), one(U)),
    "byteswap": ("i.byteswap()", lambda L, a: a.byteswap(), one(I)),
    "flat": ("a.flat[idx]", lambda L, a, i: a.flat[i], lambda r, n: [U(r, n), r.integers(0, n, n)]),
    "to_device": ("a.to_device('cpu')", lambda L, a: a.to_device("cpu"), one(U)),
}


def _inplace(x, f):
    f(x)
    return x


for _key, (_name, _fn, _make, *_sizes) in METHODS.items():
    case(_name, _fn, _make, sizes=_sizes[0] if _sizes else N, group="method",
         check="partition" if "partition" in _key else "close",
         note="includes a copy, as the call sorts in place" if _key in ("sort", "partition") else "")

# ---------------------------------------------------------------- top-level functions
F = "function"
lst = lambda r, n: [U(r, n).tolist()]

case("np.all(m)", lambda L, m: L.all(m), lambda r, n: [numpy.ones(n, bool)])
case("np.any(m)", lambda L, m: L.any(m), lambda r, n: [numpy.zeros(n, bool)])
case("np.allclose(a, b)", lambda L, a, b: L.allclose(a, b), lambda r, n: [U(r, n)] * 2)
case("np.amax(a)", lambda L, a: L.amax(a), one(U))
case("np.amin(a)", lambda L, a: L.amin(a), one(U))
case("np.max(a)", lambda L, a: L.max(a), one(U))
case("np.min(a)", lambda L, a: L.min(a), one(U))
case("np.angle(z)", lambda L, z: L.angle(z), one(C))
case("np.append(a, b)", lambda L, a, b: L.append(a, b), two(U))
case("np.apply_along_axis(f, 1, A)", lambda L, a: L.apply_along_axis(lambda row: row.sum(), 1, a), one(M), sizes=MAT)
case("np.apply_over_axes(np.sum, A, [0, 1])", lambda L, a: L.apply_over_axes(L.sum, a, [0, 1]), one(M), sizes=MAT)
case("np.arange(n)", lambda L, n: L.arange(n), lambda r, n: [n])
case("np.arange(0.0, n, 1.0)", lambda L, n: L.arange(0.0, n, 1.0), lambda r, n: [n])
case("np.argmax(a)", lambda L, a: L.argmax(a), one(U))
case("np.argmin(a)", lambda L, a: L.argmin(a), one(U))
case("np.argpartition(a, k)", lambda L, a: L.argpartition(a, a.size // 2), one(U), check="partition")
case("np.argsort(a)", lambda L, a: L.argsort(a), one(U))
case("np.argwhere(m)", lambda L, m: L.argwhere(m), one(B))
case("np.around(a, 2)", lambda L, a: L.around(a, 2), one(S))
case("np.round(a, 2)", lambda L, a: L.round(a, 2), one(S))
case("np.array(a)", lambda L, a: L.array(a), one(U))
case("np.array(list)", lambda L, x: L.array(x), lst, sizes=LIST)
case("np.asarray(list)", lambda L, x: L.asarray(x), lst, sizes=LIST)
case("np.asanyarray(list)", lambda L, x: L.asanyarray(x), lst, sizes=LIST)
case("np.ascontiguousarray(A.T)", lambda L, a: L.ascontiguousarray(a.T), one(M), sizes=MAT)
case("np.asfortranarray(A)", lambda L, a: L.asfortranarray(a), one(M), sizes=MAT)
case("np.asarray_chkfinite(a)", lambda L, a: L.asarray_chkfinite(a), one(U))
case("np.astype(a, float32)", lambda L, a: L.astype(a, L.float32), one(U))
case("np.require(A.T, requirements='C')", lambda L, a: L.require(a.T, requirements="C"), one(M), sizes=MAT)
case("np.from_dlpack(a)", lambda L, a: L.from_dlpack(a), one(U))
case("np.bincount(i)", lambda L, i: L.bincount(i), lambda r, n: [I(r, n, 1000)])
case("np.block([[A, B], [B, A]])", lambda L, a, b: L.block([[a, b], [b, a]]), two(M), sizes=MAT)
case("np.broadcast(x, y).shape", lambda L, x, y: L.broadcast(x[:, None], y[None, :]).shape, two(V))
case("np.broadcast_shapes((k, 1), (1, k))", lambda L, k: L.broadcast_shapes((k, 1), (1, k)), lambda r, n: [side(n)],
     sizes=MAT)
case("np.c_[a, b]", lambda L, a, b: L.c_[a, b], two(U))
case("np.r_[a, b]", lambda L, a, b: L.r_[a, b], two(U))
case("np.mgrid[0:k, 0:k]", lambda L, k: L.mgrid[0:k, 0:k], lambda r, n: [side(n)], sizes=MAT)
case("np.ogrid[0:k, 0:k]", lambda L, k: L.ogrid[0:k, 0:k], lambda r, n: [side(n)], sizes=MAT)
case("np.mask_indices(k, np.triu)", lambda L, k: L.mask_indices(k, L.triu), lambda r, n: [side(n)], sizes=MAT)
case("np.may_share_memory(a, a[::2])", lambda L, a: L.may_share_memory(a, a[::2]), one(U))
case("np.shares_memory(a, a[::2])", lambda L, a: L.shares_memory(a, a[::2]), one(U))
case("np.piecewise(a, [a < 0.5, a >= 0.5], [f, g])",
     lambda L, a: L.piecewise(a, [a < 0.5, a >= 0.5], [lambda x: -x, lambda x: 2 * x]), one(U))
case("np.poly1d(p)(x)", lambda L, p, x: L.poly1d(p)(x), lambda r, n: [U(r, 10), U(r, n)])
case("np.array_equal(a, b)", lambda L, a, b: L.array_equal(a, b), lambda r, n: [U(r, n)] * 2)
case("np.array_equiv(a, b)", lambda L, a, b: L.array_equiv(a, b), lambda r, n: [U(r, n)] * 2)
case("np.array_split(a, 7)", lambda L, a: L.array_split(a, 7), one(U))
case("np.atleast_1d(a)", lambda L, a: L.atleast_1d(a), one(U))
case("np.atleast_2d(a)", lambda L, a: L.atleast_2d(a), one(U))
case("np.atleast_3d(a)", lambda L, a: L.atleast_3d(a), one(U))
case("np.average(a, weights=w)", lambda L, a, w: L.average(a, weights=w), two(U))
for _w in ("bartlett", "blackman", "hamming", "hanning"):
    case(f"np.{_w}(n)", lambda L, n, _w=_w: getattr(L, _w)(n), lambda r, n: [n])
case("np.kaiser(n, 14)", lambda L, n: L.kaiser(n, 14), lambda r, n: [n])
case("np.broadcast_arrays(x, y)", lambda L, x, y: L.broadcast_arrays(x[:, None], y[None, :]), two(V))
case("np.broadcast_to(x, (k, k))", lambda L, x: L.broadcast_to(x, (x.size, x.size)), one(V))
case("np.choose(i, choices)", lambda L, i, x, y, z: L.choose(i, [x, y, z]), lambda r, n: [I(r, n, 3), U(r, n), U(r, n), U(r, n)])
case("np.clip(a, 0.2, 0.8)", lambda L, a: L.clip(a, 0.2, 0.8), one(U))
case("np.column_stack((a, b))", lambda L, a, b: L.column_stack((a, b)), two(U))
case("np.compress(m, a)", lambda L, m, a: L.compress(m, a), lambda r, n: [B(r, n), U(r, n)])
case("np.concatenate((a, b))", lambda L, a, b: L.concatenate((a, b)), two(U))
case("np.concat((a, b))", lambda L, a, b: L.concat((a, b)), two(U))
case("np.convolve(a, k)", lambda L, a, k: L.convolve(a, k), lambda r, n: [U(r, n), U(r, 10)])
case("np.correlate(a, k)", lambda L, a, k: L.correlate(a, k), lambda r, n: [U(r, n), U(r, 10)])
case("np.copy(a)", lambda L, a: L.copy(a), one(U))
case("np.copyto(dst, src)", lambda L, d, s: L.copyto(d, s) or d, two(U))
case("np.corrcoef(X)", lambda L, x: L.corrcoef(x), lambda r, n: [U(r, n).reshape(10, -1)])
case("np.cov(X)", lambda L, x: L.cov(x), lambda r, n: [U(r, n).reshape(10, -1)])
case("np.count_nonzero(m)", lambda L, m: L.count_nonzero(m), one(B))
case("np.cross(a, b)", lambda L, a, b: L.cross(a, b), lambda r, n: [U(r, n - n % 3).reshape(-1, 3), U(r, n - n % 3).reshape(-1, 3)])
case("np.cumprod(a)", lambda L, a: L.cumprod(a), lambda r, n: [1 + (U(r, n) - 0.5) * 1e-6])
case("np.cumsum(a)", lambda L, a: L.cumsum(a), one(U))
case("np.cumulative_prod(a)", lambda L, a: L.cumulative_prod(a), lambda r, n: [1 + (U(r, n) - 0.5) * 1e-6])
case("np.cumulative_sum(a)", lambda L, a: L.cumulative_sum(a), one(U))
case("np.delete(a, idx)", lambda L, a, i: L.delete(a, i), lambda r, n: [U(r, n), numpy.arange(0, n, 10)])
case("np.diag(v)", lambda L, v: L.diag(v), one(V))
case("np.diag(A)", lambda L, a: L.diag(a), one(M), sizes=MAT)
case("np.diag_indices(k)", lambda L, k: L.diag_indices(k), lambda r, n: [side(n)])
case("np.diag_indices_from(A)", lambda L, a: L.diag_indices_from(a), one(M), sizes=MAT)
case("np.diagflat(v)", lambda L, v: L.diagflat(v), one(V))
case("np.diagonal(A)", lambda L, a: L.diagonal(a), one(M), sizes=MAT)
case("np.diff(a)", lambda L, a: L.diff(a), one(U))
case("np.digitize(a, bins)", lambda L, a, b: L.digitize(a, b), lambda r, n: [U(r, n), numpy.linspace(0, 1, 50)])
case("np.divmod(a, b)", lambda L, a, b: L.divmod(a, b), lambda r, n: [S(r, n), U(r, n)])
case("np.dot(a, b)", lambda L, a, b: L.dot(a, b), two(U))
case("np.dot(A, B)", lambda L, a, b: L.dot(a, b), two(M), sizes=MAT, check="linalg")
case("np.dsplit(X, 2)", lambda L, x: L.dsplit(x, 2), lambda r, n: [U(r, n).reshape(-1, 5, 2)])
case("np.dstack((a, b))", lambda L, a, b: L.dstack((a, b)), two(U))
case("np.ediff1d(a)", lambda L, a: L.ediff1d(a), one(U))
case("np.einsum('ij,jk->ik', A, B)", lambda L, a, b: L.einsum("ij,jk->ik", a, b), two(M), sizes=MAT, check="linalg")
case("np.einsum('i,i->', a, b)", lambda L, a, b: L.einsum("i,i->", a, b), two(U))
case("np.einsum_path('ij,jk,kl->il', A, B, C)", lambda L, a, b, c: L.einsum_path("ij,jk,kl->il", a, b, c, optimize="greedy"),
     lambda r, n: [M(r, n), M(r, n), M(r, n)], sizes=MAT, check="path")
case("np.empty(n)", lambda L, n: L.empty(n), lambda r, n: [n], check="shape")
case("np.empty_like(a)", lambda L, a: L.empty_like(a), one(U), check="shape")
case("np.expand_dims(a, 0)", lambda L, a: L.expand_dims(a, 0), one(U))
case("np.extract(m, a)", lambda L, m, a: L.extract(m, a), lambda r, n: [B(r, n), U(r, n)])
case("np.eye(k)", lambda L, k: L.eye(k), lambda r, n: [side(n)])
case("np.identity(k)", lambda L, k: L.identity(k), lambda r, n: [side(n)])
case("np.fill_diagonal(A, 0)", lambda L, a: L.fill_diagonal(a, 0.0) or a, one(M), sizes=MAT)
case("np.fix(a)", lambda L, a: L.fix(a), one(S))
case("np.flatnonzero(m)", lambda L, m: L.flatnonzero(m), one(B))
case("np.flip(a)", lambda L, a: L.flip(a), one(U))
case("np.fliplr(A)", lambda L, a: L.fliplr(a), one(M), sizes=MAT)
case("np.flipud(A)", lambda L, a: L.flipud(a), one(M), sizes=MAT)
case("np.frexp(a)", lambda L, a: L.frexp(a), one(S))
case("np.ldexp(a, e)", lambda L, a, e: L.ldexp(a, e), lambda r, n: [U(r, n), I(r, n, 10)])
case("np.modf(a)", lambda L, a: L.modf(a), one(S))
case("np.frombuffer(bytes)", lambda L, b: L.frombuffer(b), lambda r, n: [U(r, n).tobytes()])
case("np.fromstring(text, sep=' ')", lambda L, s: L.fromstring(s, sep=" "), lambda r, n: [" ".join(map(repr, U(r, n).tolist()))], sizes=LIST)
case("np.fromfunction(f, (n,))", lambda L, n: L.fromfunction(lambda i: i * 2.0, (n,)), lambda r, n: [n])
case("np.fromiter(list, float)", lambda L, x: L.fromiter(x, L.float64, count=len(x)), lst, sizes=LIST)
case("np.frompyfunc(f, 1, 1)(a)", lambda L, a: L.frompyfunc(lambda x: x + 1.0, 1, 1)(a), one(U), sizes=PY)
case("np.vectorize(f)(a)", lambda L, a: L.vectorize(lambda x: x + 1.0)(a), one(U), sizes=PY)
case("np.full(n, 3.0)", lambda L, n: L.full(n, 3.0), lambda r, n: [n])
case("np.full_like(a, 3.0)", lambda L, a: L.full_like(a, 3.0), one(U))
case("np.ones(n)", lambda L, n: L.ones(n), lambda r, n: [n])
case("np.ones_like(a)", lambda L, a: L.ones_like(a), one(U))
case("np.zeros(n)", lambda L, n: L.zeros(n), lambda r, n: [n])
case("np.zeros_like(a)", lambda L, a: L.zeros_like(a), one(U))
case("np.linspace(0, 1, n)", lambda L, n: L.linspace(0, 1, n), lambda r, n: [n])
case("np.logspace(0, 3, n)", lambda L, n: L.logspace(0, 3, n), lambda r, n: [n])
case("np.geomspace(1, 1000, n)", lambda L, n: L.geomspace(1, 1000, n), lambda r, n: [n])
case("np.gradient(a)", lambda L, a: L.gradient(a), one(U))
case("np.histogram(a, 50)", lambda L, a: L.histogram(a, 50), one(U))
case("np.histogram_bin_edges(a, 50)", lambda L, a: L.histogram_bin_edges(a, 50), one(U))
case("np.histogram2d(x, y, 20)", lambda L, x, y: L.histogram2d(x, y, 20), two(U))
case("np.histogramdd(X, 10)", lambda L, x: L.histogramdd(x, 10), lambda r, n: [U(r, n - n % 3).reshape(-1, 3)])
case("np.hsplit(a, 2)", lambda L, a: L.hsplit(a, 2), one(U))
case("np.vsplit(A, 2)", lambda L, a: L.vsplit(a, 2), one(M), sizes=MAT)
case("np.split(a, 2)", lambda L, a: L.split(a, 2), one(U))
case("np.unstack(A)", lambda L, a: L.unstack(a), one(M), sizes=MAT)
case("np.hstack((a, b))", lambda L, a, b: L.hstack((a, b)), two(U))
case("np.vstack((a, b))", lambda L, a, b: L.vstack((a, b)), two(U))
case("np.stack((a, b))", lambda L, a, b: L.stack((a, b)), two(U))
case("np.i0(a)", lambda L, a: L.i0(a), one(U))
case("np.imag(z)", lambda L, z: L.imag(z), one(C))
case("np.real(z)", lambda L, z: L.real(z), one(C))
case("np.real_if_close(z)", lambda L, z: L.real_if_close(z), lambda r, n: [U(r, n) + 1e-20j])
case("np.indices((k, k))", lambda L, k: L.indices((k, k)), lambda r, n: [side(n)])
case("np.inner(a, b)", lambda L, a, b: L.inner(a, b), two(U))
case("np.insert(a, idx, 0)", lambda L, a, i: L.insert(a, i, 0.0), lambda r, n: [U(r, n), numpy.arange(0, n, 10)])
case("np.interp(x, xp, fp)", lambda L, x, xp, fp: L.interp(x, xp, fp), lambda r, n: [U(r, n), numpy.linspace(0, 1, 1000), U(r, 1000)])
for _s in ("intersect1d", "setdiff1d", "setxor1d", "union1d"):
    case(f"np.{_s}(i, j)", lambda L, a, b, _s=_s: getattr(L, _s)(a, b), lambda r, n: [I(r, n, n), I(r, n, n)])
case("np.isin(i, j)", lambda L, a, b: L.isin(a, b), lambda r, n: [I(r, n, n), I(r, n, n)])
case("np.isclose(a, b)", lambda L, a, b: L.isclose(a, b), two(U))
case("np.iscomplex(z)", lambda L, z: L.iscomplex(z), one(C))
case("np.isreal(z)", lambda L, z: L.isreal(z), one(C))
case("np.iscomplexobj(a)", lambda L, a: L.iscomplexobj(a), one(U))
case("np.isrealobj(a)", lambda L, a: L.isrealobj(a), one(U))
case("np.isfortran(A)", lambda L, a: L.isfortran(a), one(M), sizes=MAT)
case("np.isneginf(a)", lambda L, a: L.isneginf(a), one(S))
case("np.isposinf(a)", lambda L, a: L.isposinf(a), one(S))
case("np.ix_(x, y)", lambda L, x, y: L.ix_(x, y), lambda r, n: [I(r, side(n), 10), I(r, side(n), 10)])
case("np.kron(A, B)", lambda L, a, b: L.kron(a, b), lambda r, n: [U(r, max(2, round(n**0.25)) ** 2).reshape(max(2, round(n**0.25)), -1)] * 2)
case("np.lexsort((i, a))", lambda L, i, a: L.lexsort((i, a)), lambda r, n: [I(r, n), U(r, n)])
case("np.matmul(A, B)", lambda L, a, b: L.matmul(a, b), two(M), sizes=MAT, check="linalg")
case("np.matrix_transpose(A)", lambda L, a: L.matrix_transpose(a), one(M), sizes=MAT)
case("np.matvec(A, v)", lambda L, a, v: L.matvec(a, v), lambda r, n: [M(r, n), V(r, n)], sizes=MAT, check="linalg")
case("np.vecmat(v, A)", lambda L, v, a: L.vecmat(v, a), lambda r, n: [V(r, n), M(r, n)], sizes=MAT, check="linalg")
case("np.vecdot(X, Y)", lambda L, a, b: L.vecdot(a, b), lambda r, n: [U(r, n).reshape(-1, 10), U(r, n).reshape(-1, 10)])
case("np.vdot(a, b)", lambda L, a, b: L.vdot(a, b), two(U))
case("np.tensordot(A, B, 1)", lambda L, a, b: L.tensordot(a, b, 1), two(M), sizes=MAT, check="linalg")
case("np.outer(x, y)", lambda L, x, y: L.outer(x, y), two(V))
case("np.mean(a)", lambda L, a: L.mean(a), one(U))
case("np.median(a)", lambda L, a: L.median(a), one(U))
case("np.std(a)", lambda L, a: L.std(a), one(U))
case("np.var(a)", lambda L, a: L.var(a), one(U))
case("np.sum(a)", lambda L, a: L.sum(a), one(U))
case("np.sum(A, axis=0)", lambda L, a: L.sum(a, axis=0), one(M), sizes=MAT)
case("np.sum(A, axis=1)", lambda L, a: L.sum(a, axis=1), one(M), sizes=MAT + [390_625])
case("np.sum(M, axis=1)", lambda L, m: L.sum(m, axis=1), lambda r, n: [M(r, n) > 0.5], sizes=MAT + [390_625],
     note="M is bool")
case("np.prod(a)", lambda L, a: L.prod(a), lambda r, n: [1 + (U(r, n) - 0.5) * 1e-6])
case("np.ptp(a)", lambda L, a: L.ptp(a), one(U))
case("np.percentile(a, 90)", lambda L, a: L.percentile(a, 90), one(U))
case("np.quantile(a, 0.9)", lambda L, a: L.quantile(a, 0.9), one(U))
for _f, _call in (("nanargmax", "(a)"), ("nanargmin", "(a)"), ("nancumprod", "(a)"), ("nancumsum", "(a)"), ("nanmax", "(a)"),
                  ("nanmean", "(a)"), ("nanmedian", "(a)"), ("nanmin", "(a)"), ("nanprod", "(a)"), ("nanstd", "(a)"),
                  ("nansum", "(a)"), ("nanvar", "(a)")):
    _mk = (lambda r, n: [numpy.where(numpy.isnan(x := Un(r, n)), numpy.nan, 1 + (x - 0.5) * 1e-6)]) if "prod" in _f else one(Un)
    case(f"np.{_f}(a with NaN)", lambda L, a, _f=_f: getattr(L, _f)(a), _mk)
case("np.nanpercentile(a with NaN, 90)", lambda L, a: L.nanpercentile(a, 90), one(Un))
case("np.nanquantile(a with NaN, 0.9)", lambda L, a: L.nanquantile(a, 0.9), one(Un))
case("np.nan_to_num(a with NaN)", lambda L, a: L.nan_to_num(a), one(Un))
case("np.meshgrid(x, y)", lambda L, x, y: L.meshgrid(x, y), two(V))
case("np.moveaxis(A, 0, 1)", lambda L, a: L.moveaxis(a, 0, 1), one(M), sizes=MAT)
case("np.rollaxis(A, 1)", lambda L, a: L.rollaxis(a, 1), one(M), sizes=MAT)
case("np.swapaxes(A, 0, 1)", lambda L, a: L.swapaxes(a, 0, 1), one(M), sizes=MAT)
case("np.transpose(A)", lambda L, a: L.transpose(a), one(M), sizes=MAT)
case("np.permute_dims(A)", lambda L, a: L.permute_dims(a), one(M), sizes=MAT)
case("list(np.ndenumerate(a))", lambda L, a: list(L.ndenumerate(a)), one(U), sizes=PY, check="pairs")
case("list(np.ndindex(k, k))", lambda L, k: list(L.ndindex(k, k)), lambda r, n: [side(n)], sizes=PY)
case("np.ndim(a)", lambda L, a: L.ndim(a), one(U))
case("np.shape(a)", lambda L, a: L.shape(a), one(U))
case("np.size(a)", lambda L, a: L.size(a), one(U))
case("np.nonzero(m)", lambda L, m: L.nonzero(m), one(B))
case("np.packbits(m)", lambda L, m: L.packbits(m), one(B))
case("np.unpackbits(u8)", lambda L, u: L.unpackbits(u), lambda r, n: [r.integers(0, 256, max(1, n // 8), dtype=numpy.uint8)])
case("np.pad(a, 10)", lambda L, a: L.pad(a, 10), one(U))
case("np.partition(a, k)", lambda L, a: L.partition(a, a.size // 2), one(U), check="partition")
case("np.place(a, m, 0)", lambda L, a, m: L.place(a, m, 0.0) or a, lambda r, n: [U(r, n), B(r, n)])
case("np.putmask(a, m, 0)", lambda L, a, m: L.putmask(a, m, 0.0) or a, lambda r, n: [U(r, n), B(r, n)])
case("np.put(a, idx, 0)", lambda L, a, i: L.put(a, i, 0.0) or a, lambda r, n: [U(r, n), numpy.arange(0, n, 10)])
case("np.put_along_axis(A, idx, 0, 1)", lambda L, a, i: L.put_along_axis(a, i, 0.0, 1) or a,
     lambda r, n: [M(r, n), r.integers(0, side(n), (side(n), 3))], sizes=MAT)
case("np.take(a, idx)", lambda L, a, i: L.take(a, i), lambda r, n: [U(r, n), r.integers(0, n, n)])
case("np.take_along_axis(A, idx, 1)", lambda L, a, i: L.take_along_axis(a, i, 1),
     lambda r, n: [M(r, n), r.integers(0, side(n), (side(n), side(n)))], sizes=MAT)
case("np.poly(roots)", lambda L, x: L.poly(x), lambda r, n: [U(r, side(n))])
case("np.polyadd(p, q)", lambda L, p, q: L.polyadd(p, q), two(U))
case("np.polysub(p, q)", lambda L, p, q: L.polysub(p, q), two(U))
case("np.polymul(p, q)", lambda L, p, q: L.polymul(p, q), lambda r, n: [U(r, n), U(r, 10)])
case("np.polydiv(p, q)", lambda L, p, q: L.polydiv(p, q), lambda r, n: [U(r, n), 1 + U(r, 10)])
case("np.polyder(p)", lambda L, p: L.polyder(p), one(U))
case("np.polyint(p)", lambda L, p: L.polyint(p), one(U))
case("np.polyval(p, x)", lambda L, p, x: L.polyval(p, x), lambda r, n: [U(r, 10), U(r, n)])
case("np.polyfit(x, y, 3)", lambda L, x, y: L.polyfit(x, y, 3), two(U), check="linalg")
case("np.roots(p)", lambda L, p: L.roots(p), lambda r, n: [1 + U(r, side(n))], sizes=[100, 1_024, 10_000], check="eigvals")
case("np.ravel(A)", lambda L, a: L.ravel(a), one(M), sizes=MAT)
case("np.reshape(a, (-1, 10))", lambda L, a: L.reshape(a, (-1, 10)), one(U))
case("np.resize(a, 2n)", lambda L, a: L.resize(a, 2 * a.size), one(U))
case("np.repeat(a, 2)", lambda L, a: L.repeat(a, 2), one(U))
case("np.tile(a, 2)", lambda L, a: L.tile(a, 2), one(U))
case("np.ravel_multi_index((i, j), (k, k))", lambda L, i, j: L.ravel_multi_index((i, j), (1000, 1000)),
     lambda r, n: [I(r, n, 1000), I(r, n, 1000)])
case("np.unravel_index(idx, (k, k))", lambda L, i: L.unravel_index(i, (1000, 1000)), lambda r, n: [I(r, n, 1_000_000)])
case("np.roll(a, 3)", lambda L, a: L.roll(a, 3), one(U))
case("np.rot90(A)", lambda L, a: L.rot90(a), one(M), sizes=MAT)
case("np.searchsorted(s, v)", lambda L, s, v: L.searchsorted(s, v), lambda r, n: [numpy.sort(U(r, n)), U(r, n)])
case("np.select([m1, m2], [a, b])", lambda L, m1, m2, a, b: L.select([m1, m2], [a, b], 0.0),
     lambda r, n: [B(r, n), B(r, n), U(r, n), U(r, n)])
case("np.sinc(a)", lambda L, a: L.sinc(a), one(S))
case("np.sort(a)", lambda L, a: L.sort(a), one(U))
case("np.sort(i)", lambda L, a: L.sort(a), lambda r, n: [I(r, n, 1 << 30)])
case("np.sort_complex(z)", lambda L, z: L.sort_complex(z), one(C))
case("np.squeeze(a)", lambda L, a: L.squeeze(a), lambda r, n: [U(r, n).reshape(1, n)])
case("np.trace(A)", lambda L, a: L.trace(a), one(M), sizes=MAT)
case("np.trapezoid(a)", lambda L, a: L.trapezoid(a), one(U))
case("np.tri(k)", lambda L, k: L.tri(k), lambda r, n: [side(n)])
case("np.tril(A)", lambda L, a: L.tril(a), one(M), sizes=MAT)
case("np.triu(A)", lambda L, a: L.triu(a), one(M), sizes=MAT)
case("np.tril_indices(k)", lambda L, k: L.tril_indices(k), lambda r, n: [side(n)], sizes=MAT)
case("np.triu_indices(k)", lambda L, k: L.triu_indices(k), lambda r, n: [side(n)], sizes=MAT)
case("np.tril_indices_from(A)", lambda L, a: L.tril_indices_from(a), one(M), sizes=MAT)
case("np.triu_indices_from(A)", lambda L, a: L.triu_indices_from(a), one(M), sizes=MAT)
case("np.trim_zeros(a)", lambda L, a: L.trim_zeros(a), lambda r, n: [numpy.concatenate([numpy.zeros(10), U(r, n), numpy.zeros(10)])])
case("np.unique(a)", lambda L, a: L.unique(a), one(U))
case("np.unique(i)", lambda L, a: L.unique(a), lambda r, n: [I(r, n, 1000)])
case("np.unique_all(a)", lambda L, a: L.unique_all(a), one(U))
case("np.unique_counts(a)", lambda L, a: L.unique_counts(a), one(U))
case("np.unique_inverse(a)", lambda L, a: L.unique_inverse(a), one(U))
case("np.unique_values(a)", lambda L, a: L.unique_values(a), one(U))
case("np.unwrap(p)", lambda L, p: L.unwrap(p), lambda r, n: [numpy.cumsum(S(r, n))])
case("np.vander(x, 5)", lambda L, x: L.vander(x, 5), lambda r, n: [U(r, max(1, n // 5))])
case("np.where(a > b, a, b)", lambda L, a, b: L.where(a > b, a, b), two(U))
case("np.where(m)", lambda L, m: L.where(m), one(B))
case("np.add.reduce(a)", lambda L, a: L.add.reduce(a), one(U), group="ufunc method")
case("np.add.accumulate(a)", lambda L, a: L.add.accumulate(a), one(U), group="ufunc method")
case("np.add.outer(x, y)", lambda L, x, y: L.add.outer(x, y), two(V), group="ufunc method")
case("np.add.reduceat(a, idx)", lambda L, a, i: L.add.reduceat(a, i), lambda r, n: [U(r, n), numpy.arange(0, n, 10)], group="ufunc method")
case("np.add.at(a, idx, 1)", lambda L, a, i: (L.add.at(c := a.copy(), i, 1.0), c)[1], lambda r, n: [U(r, n), r.integers(0, n, n)],
     group="ufunc method", note="includes a copy, as the call adds in place")
case("np.maximum.reduce(a)", lambda L, a: L.maximum.reduce(a), one(U), group="ufunc method")

# ---------------------------------------------------------------- numpy.linalg
LA = "linalg"
case("np.linalg.cholesky(A)", lambda L, a: L.linalg.cholesky(a), one(SPD), sizes=MAT, group=LA, check="linalg")
case("np.linalg.cond(A)", lambda L, a: L.linalg.cond(a), one(SPD), sizes=MAT, group=LA, check="linalg")
case("np.linalg.cross(a, b)", lambda L, a, b: L.linalg.cross(a, b),
     lambda r, n: [U(r, n - n % 3).reshape(-1, 3), U(r, n - n % 3).reshape(-1, 3)], group=LA)
case("np.linalg.det(A)", lambda L, a: L.linalg.det(a), one(SPD), sizes=MAT, group=LA, check="linalg")
case("np.linalg.diagonal(A)", lambda L, a: L.linalg.diagonal(a), one(M), sizes=MAT, group=LA)
case("np.linalg.eig(A)", lambda L, a: L.linalg.eig(a), one(M), sizes=MAT[:4], group=LA, check="eig")
case("np.linalg.eigh(A)", lambda L, a: L.linalg.eigh(a), one(SPD), sizes=MAT, group=LA, check="sign")
case("np.linalg.eigvals(A)", lambda L, a: L.linalg.eigvals(a), one(M), sizes=MAT[:4], group=LA, check="eigvals")
case("np.linalg.eigvalsh(A)", lambda L, a: L.linalg.eigvalsh(a), one(SPD), sizes=MAT, group=LA, check="linalg")
case("np.linalg.inv(A)", lambda L, a: L.linalg.inv(a), one(SPD), sizes=MAT, group=LA, check="linalg")
case("np.linalg.lstsq(A, b)", lambda L, a, b: L.linalg.lstsq(a, b), lambda r, n: [M(r, n), V(r, n)], sizes=MAT, group=LA, check="linalg")
case("np.linalg.matmul(A, B)", lambda L, a, b: L.linalg.matmul(a, b), two(M), sizes=MAT, group=LA, check="linalg")
case("np.linalg.matrix_norm(A)", lambda L, a: L.linalg.matrix_norm(a), one(M), sizes=MAT, group=LA, check="linalg")
case("np.linalg.matrix_power(A, 3)", lambda L, a: L.linalg.matrix_power(a, 3), lambda r, n: [M(r, n) / side(n)], sizes=MAT, group=LA, check="linalg")
case("np.linalg.matrix_rank(A)", lambda L, a: L.linalg.matrix_rank(a), one(M), sizes=MAT, group=LA, check="linalg")
case("np.linalg.matrix_transpose(A)", lambda L, a: L.linalg.matrix_transpose(a), one(M), sizes=MAT, group=LA)
case("np.linalg.multi_dot([A, B, C])", lambda L, a, b, c: L.linalg.multi_dot([a, b, c]), lambda r, n: [M(r, n), M(r, n), M(r, n)],
     sizes=MAT, group=LA, check="linalg")
case("np.linalg.norm(a)", lambda L, a: L.linalg.norm(a), one(U), group=LA, check="linalg")
case("np.linalg.norm(A)", lambda L, a: L.linalg.norm(a), one(M), sizes=MAT, group=LA, check="linalg")
case("np.linalg.outer(x, y)", lambda L, x, y: L.linalg.outer(x, y), two(V), group=LA)
case("np.linalg.pinv(A)", lambda L, a: L.linalg.pinv(a), one(M), sizes=MAT, group=LA, check="linalg")
case("np.linalg.qr(A)", lambda L, a: L.linalg.qr(a), one(M), sizes=MAT, group=LA, check="sign")
case("np.linalg.slogdet(A)", lambda L, a: L.linalg.slogdet(a), one(SPD), sizes=MAT, group=LA, check="linalg")
case("np.linalg.solve(A, B)", lambda L, a, b: L.linalg.solve(a, b), lambda r, n: [SPD(r, n), M(r, n)], sizes=MAT, group=LA, check="linalg")
case("np.linalg.svd(A)", lambda L, a: L.linalg.svd(a), one(M), sizes=MAT, group=LA, check="sign")
case("np.linalg.svdvals(A)", lambda L, a: L.linalg.svdvals(a), one(M), sizes=MAT, group=LA, check="linalg")
case("np.linalg.tensordot(A, B, 1)", lambda L, a, b: L.linalg.tensordot(a, b, axes=1), two(M), sizes=MAT, group=LA, check="linalg")
case("np.linalg.tensorinv(A, 1)", lambda L, a: L.linalg.tensorinv(a, ind=1), one(SPD), sizes=MAT, group=LA, check="linalg")
case("np.linalg.tensorsolve(A, b)", lambda L, a, b: L.linalg.tensorsolve(a, b), lambda r, n: [SPD(r, n), V(r, n)], sizes=MAT,
     group=LA, check="linalg")
case("np.linalg.trace(A)", lambda L, a: L.linalg.trace(a), one(M), sizes=MAT, group=LA)
case("np.linalg.vecdot(X, Y)", lambda L, a, b: L.linalg.vecdot(a, b), lambda r, n: [U(r, n).reshape(-1, 10), U(r, n).reshape(-1, 10)], group=LA)
case("np.linalg.vector_norm(a)", lambda L, a: L.linalg.vector_norm(a), one(U), group=LA, check="linalg")

# ---------------------------------------------------------------- numpy.fft
FT = "fft"
_spec = lambda r, n: [numpy.fft.rfft(U(r, n))]
_spec2 = lambda r, n: [numpy.fft.rfft2(M(r, n))]
case("np.fft.fft(a)", lambda L, a: L.fft.fft(a), one(U), group=FT, check="linalg")
case("np.fft.ifft(z)", lambda L, z: L.fft.ifft(z), one(C), group=FT, check="linalg")
case("np.fft.rfft(a)", lambda L, a: L.fft.rfft(a), one(U), group=FT, check="linalg")
case("np.fft.irfft(z)", lambda L, z: L.fft.irfft(z), _spec, group=FT, check="linalg")
case("np.fft.hfft(z)", lambda L, z: L.fft.hfft(z), _spec, group=FT, check="linalg")
case("np.fft.ihfft(a)", lambda L, a: L.fft.ihfft(a), one(U), group=FT, check="linalg")
case("np.fft.fft2(A)", lambda L, a: L.fft.fft2(a), one(M), sizes=MAT, group=FT, check="linalg")
case("np.fft.ifft2(A)", lambda L, a: L.fft.ifft2(a), one(M), sizes=MAT, group=FT, check="linalg")
case("np.fft.rfft2(A)", lambda L, a: L.fft.rfft2(a), one(M), sizes=MAT, group=FT, check="linalg")
case("np.fft.irfft2(Z)", lambda L, z: L.fft.irfft2(z), _spec2, sizes=MAT, group=FT, check="linalg")
case("np.fft.fftn(A)", lambda L, a: L.fft.fftn(a), one(M), sizes=MAT, group=FT, check="linalg")
case("np.fft.ifftn(A)", lambda L, a: L.fft.ifftn(a), one(M), sizes=MAT, group=FT, check="linalg")
case("np.fft.rfftn(A)", lambda L, a: L.fft.rfftn(a), one(M), sizes=MAT, group=FT, check="linalg")
case("np.fft.irfftn(Z)", lambda L, z: L.fft.irfftn(z), _spec2, sizes=MAT, group=FT, check="linalg")
case("np.fft.fftfreq(n)", lambda L, n: L.fft.fftfreq(n), lambda r, n: [n], group=FT)
case("np.fft.rfftfreq(n)", lambda L, n: L.fft.rfftfreq(n), lambda r, n: [n], group=FT)
case("np.fft.fftshift(a)", lambda L, a: L.fft.fftshift(a), one(U), group=FT)
case("np.fft.ifftshift(a)", lambda L, a: L.fft.ifftshift(a), one(U), group=FT)

# ---------------------------------------------------------------- numpy.random
# name -> positional parameters before size; the same for Generator methods and the legacy functions.
DISTRIBUTIONS = {
    "beta": (2.0, 5.0), "binomial": (10, 0.5), "chisquare": (3.0,), "exponential": (1.0,), "f": (5.0, 10.0),
    "gamma": (2.0,), "geometric": (0.3,), "gumbel": (), "hypergeometric": (10, 5, 8), "laplace": (), "logistic": (),
    "lognormal": (), "logseries": (0.6,), "negative_binomial": (5, 0.5), "noncentral_chisquare": (3.0, 2.0),
    "noncentral_f": (5.0, 10.0, 2.0), "normal": (0.0, 1.0), "pareto": (3.0,), "poisson": (4.0,), "power": (3.0,),
    "rayleigh": (), "standard_cauchy": (), "standard_exponential": (), "standard_gamma": (2.0,), "standard_normal": (),
    "standard_t": (5.0,), "triangular": (0.0, 0.5, 1.0), "uniform": (0.0, 1.0), "vonmises": (0.0, 4.0),
    "wald": (1.0, 1.0), "weibull": (2.0,), "zipf": (2.0,),
}
RG, RL = "random", "random (legacy)"
gen = lambda L, n: [L.random.default_rng(0), n]
leg = lambda L, n: [n]
seed = lambda L: L.random.seed(0)

for _d, _p in DISTRIBUTIONS.items():
    _args = ", ".join(map(str, _p + ("size=n",)))
    case(f"rng.{_d}({_args})", lambda L, g, n, _d=_d, _p=_p: getattr(g, _d)(*_p, size=n), per_lib=gen, group=RG, check="random")
    case(f"np.random.{_d}({_args})", lambda L, n, _d=_d, _p=_p: getattr(L.random, _d)(*_p, size=n), per_lib=leg, reset=seed,
         group=RL, check="random")

_pool = lambda L, n: [L.random.default_rng(0), n, L.asarray(numpy.arange(1000.0))]
_arr = lambda L, n: [L.random.default_rng(0), L.asarray(numpy.arange(float(n)))]
case("rng.integers(0, 100, size=n)", lambda L, g, n: g.integers(0, 100, size=n), per_lib=gen, group=RG, check="random")
case("rng.random(n)", lambda L, g, n: g.random(n), per_lib=gen, group=RG, check="random")
case("rng.bytes(n)", lambda L, g, n: g.bytes(n), per_lib=gen, group=RG, check="random")
case("rng.choice(pool, size=n)", lambda L, g, n, p: g.choice(p, size=n), per_lib=_pool, group=RG, check="random")
case("rng.permutation(n)", lambda L, g, n: g.permutation(n), per_lib=gen, group=RG, check="random")
case("rng.permuted(a)", lambda L, g, a: g.permuted(a), per_lib=_arr, group=RG, check="random")
case("rng.shuffle(a)", lambda L, g, a: g.shuffle(a) or a, per_lib=_arr, group=RG, check="random",
     note="shuffles the same array again on every call")
case("rng.dirichlet([1, 2, 3], size=n/3)", lambda L, g, n: g.dirichlet([1.0, 2.0, 3.0], size=max(1, n // 3)), per_lib=gen, group=RG, check="random")
case("rng.multinomial(20, p, size=n/3)", lambda L, g, n: g.multinomial(20, [0.2, 0.3, 0.5], size=max(1, n // 3)), per_lib=gen, group=RG, check="random")
case("rng.multivariate_hypergeometric([10, 20, 30], 12, size=n/3)",
     lambda L, g, n: g.multivariate_hypergeometric([10, 20, 30], 12, size=max(1, n // 3)), per_lib=gen, group=RG, check="random")
case("rng.multivariate_normal(m, cov, size=n/2, method='cholesky')",
     lambda L, g, n: g.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], size=max(1, n // 2), method="cholesky"),
     per_lib=gen, group=RG, check="random")
case("np.random.default_rng(0)", lambda L, n: L.random.default_rng(0), per_lib=leg, sizes=[1], group=RG, check="state")

case("np.random.rand(n)", lambda L, n: L.random.rand(n), per_lib=leg, reset=seed, group=RL, check="random")
case("np.random.randn(n)", lambda L, n: L.random.randn(n), per_lib=leg, reset=seed, group=RL, check="random")
case("np.random.randint(0, 100, n)", lambda L, n: L.random.randint(0, 100, n), per_lib=leg, reset=seed, group=RL, check="random")
case("np.random.random_integers(1, 100, n)", lambda L, n: L.random.random_integers(1, 100, n), per_lib=leg, reset=seed, group=RL, check="random")
for _f in ("random", "random_sample", "ranf", "sample"):
    case(f"np.random.{_f}(n)", lambda L, n, _f=_f: getattr(L.random, _f)(n), per_lib=leg, reset=seed, group=RL, check="random")
case("np.random.bytes(n)", lambda L, n: L.random.bytes(n), per_lib=leg, reset=seed, group=RL, check="random")
case("np.random.choice(pool, n)", lambda L, n, p: L.random.choice(p, n), per_lib=lambda L, n: [n, L.asarray(numpy.arange(1000.0))],
     reset=seed, group=RL, check="random")
case("np.random.permutation(n)", lambda L, n: L.random.permutation(n), per_lib=leg, reset=seed, group=RL, check="random")
case("np.random.shuffle(a)", lambda L, a: L.random.shuffle(a) or a, per_lib=lambda L, n: [L.asarray(numpy.arange(float(n)))],
     reset=seed, group=RL, check="random", note="shuffles the same array again on every call")
case("np.random.dirichlet([1, 2, 3], n/3)", lambda L, n: L.random.dirichlet([1.0, 2.0, 3.0], max(1, n // 3)), per_lib=leg, reset=seed,
     group=RL, check="random")
case("np.random.multinomial(20, p, n/3)", lambda L, n: L.random.multinomial(20, [0.2, 0.3, 0.5], max(1, n // 3)), per_lib=leg,
     reset=seed, group=RL, check="random")
case("np.random.multivariate_normal(m, cov, n/2)",
     lambda L, n: L.random.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], max(1, n // 2)), per_lib=leg, reset=seed,
     group=RL, check="random")


# ---------------------------------------------------------------- strings
ST = "strings"


def Str(r, n):  # str_ of up to 8 digits: "123456"
    return r.integers(0, 10**6, n).astype("U8")


case("np.sort(s)", lambda L, s: L.sort(s), one(Str), sizes=LIST, group=ST)
case("np.argsort(s, kind='stable')", lambda L, s: L.argsort(s, kind="stable"), one(Str), sizes=LIST, group=ST)
case("np.unique(s)", lambda L, s: L.unique(s), one(Str), sizes=LIST, group=ST)
case("np.searchsorted(sorted s, t)", lambda L, s, t: L.searchsorted(s, t), lambda r, n: [numpy.sort(Str(r, n)), Str(r, n)],
     sizes=LIST, group=ST)
case("s == t", lambda L, s, t: s == t, lambda r, n: [Str(r, n), Str(r, n)], sizes=LIST, group=ST)
case("s < t", lambda L, s, t: s < t, lambda r, n: [Str(r, n), Str(r, n)], sizes=LIST, group=ST)
case("np.add(s, t)", lambda L, s, t: L.add(s, t), lambda r, n: [Str(r, n), Str(r, n)], sizes=LIST, group=ST)
case("s.astype(float64)", lambda L, s: s.astype(L.float64), one(Str), sizes=LIST, group=ST)
case("i.astype('U8')", lambda L, a: a.astype("U8"), lambda r, n: [I(r, n, 10**6)], sizes=LIST, group=ST)
case("np.strings.upper(w)", lambda L, s: L.strings.upper(s), lambda r, n: [Word(r, n)], sizes=LIST, group=ST)
case("np.strings.str_len(w)", lambda L, s: L.strings.str_len(s), lambda r, n: [Word(r, n)], sizes=LIST, group=ST)
case("np.strings.find(s, '12')", lambda L, s: L.strings.find(s, "12"), one(Str), sizes=LIST, group=ST)
case("np.strings.startswith(s, '1')", lambda L, s: L.strings.startswith(s, "1"), one(Str), sizes=LIST, group=ST)
case("np.strings.replace(s, '1', 'one')", lambda L, s: L.strings.replace(s, "1", "one"), one(Str), sizes=LIST,
     group=ST)
case("np.strings.strip(s, '0')", lambda L, s: L.strings.strip(s, "0"), one(Str), sizes=LIST, group=ST)
case("np.strings.zfill(s, 10)", lambda L, s: L.strings.zfill(s, 10), one(Str), sizes=LIST, group=ST)


def Word(r, n):  # lowercase words of 3 to 8 letters
    letters = numpy.frombuffer(b"abcdefghijklmnopqrstuvwxyz", dtype="S1")
    w = letters[r.integers(0, 26, (n, 8))].view("S8").ravel()
    keep = r.integers(3, 9, n)
    return numpy.array([x[:k] for x, k in zip(w.tolist(), keep.tolist())], dtype="S8").astype("U8")


# ---------------------------------------------------------------- dates and times
DT = "dates and times"


def D(r, n):  # datetime64[s] from 2000 to 2030
    return r.integers(946_684_800, 1_893_456_000, n).astype("M8[s]")


def Td(r, n):  # timedelta64[s] of up to about 11 days either way
    return r.integers(-10**6, 10**6, n).astype("m8[s]")


def Days(r, n):  # datetime64[D] from 1997 to 2024
    return r.integers(10_000, 20_000, n).astype("M8[D]")


case("d + t", lambda L, d, t: d + t, lambda r, n: [D(r, n), Td(r, n)], group=DT)
case("d - e", lambda L, d, e: d - e, two(D), group=DT)
case("d < e", lambda L, d, e: d < e, two(D), group=DT)
case("np.isnat(d)", lambda L, d: L.isnat(d), one(D), group=DT)
case("d.astype('M8[D]')", lambda L, d: d.astype("M8[D]"), one(D), group=DT)
case("t.sum()", lambda L, t: t.sum(), one(Td), group=DT)
case("np.sort(d)", lambda L, d: L.sort(d), one(D), sizes=LIST, group=DT)
case("np.datetime_as_string(d)", lambda L, d: L.datetime_as_string(d), one(D), sizes=PY, group=DT)
case("np.is_busday(d)", lambda L, d: L.is_busday(d), one(Days), group=DT)
case("np.busday_count(d, e)", lambda L, d, e: L.busday_count(d, e), two(Days), group=DT)
case("np.busday_offset(d, 5, roll='forward')", lambda L, d: L.busday_offset(d, 5, roll="forward"), one(Days),
     group=DT)


# ---------------------------------------------------------------- masked arrays
MA = "masked arrays"


def masked(L, n, count=1):  # float64 with 10% of the elements masked, the same data for both libraries
    r = numpy.random.default_rng(n + count)
    out = []
    for _ in range(count):
        a, m = r.random(n), r.random(n) < 0.1
        out.append(numpy.ma.masked_array(a, mask=m) if L is numpy else L.ma.masked_array(L.asarray(a), mask=L.asarray(m)))
    return out


case("np.ma: (x + y).filled(0)", lambda L, x, y: (x + y).filled(0), per_lib=lambda L, n: masked(L, n, 2), sizes=LIST,
     group=MA)
case("np.ma: x.sum()", lambda L, x: x.sum(), per_lib=lambda L, n: masked(L, n), sizes=LIST, group=MA)
case("np.ma: x.mean()", lambda L, x: x.mean(), per_lib=lambda L, n: masked(L, n), sizes=LIST, group=MA)
case("np.ma: np.ma.log(x).filled(0)", lambda L, x: L.ma.log(x).filled(0), per_lib=lambda L, n: masked(L, n),
     sizes=LIST, group=MA)
case("np.ma: x.compressed()", lambda L, x: x.compressed(), per_lib=lambda L, n: masked(L, n), sizes=LIST, group=MA)
case("np.ma: np.ma.sort(x).filled(0)", lambda L, x: L.ma.sort(x).filled(0), per_lib=lambda L, n: masked(L, n),
     sizes=LIST, group=MA)


# ---------------------------------------------------------------- float128
F128 = "float128"
F128_NOTE = "numers' float128 is IEEE binary128, 113 bits in software; NumPy's is the C long double, on x86 80 bits in hardware"


def Q(count=1, gen=U):
    """The same float64 values as each library's own float128."""
    def make(L, n):
        r = numpy.random.default_rng(n + count)
        data = [gen(r, n) for _ in range(count)]
        return [a.astype(numpy.longdouble) if L is numpy else L.asarray(a).astype("float128") for a in data]
    return make


def quad(name, fn, make, sizes=LIST, note=""):
    case(name, fn, per_lib=make, sizes=sizes, group=F128, check="float128", note=note)


quad("q + p", lambda L, q, p: q + p, Q(2), note=F128_NOTE)
quad("q - p", lambda L, q, p: q - p, Q(2))
quad("q * p", lambda L, q, p: q * p, Q(2))
quad("q / p", lambda L, q, p: q / p, Q(2))
quad("q + 1.0", lambda L, q: q + 1.0, Q())
quad("-q", lambda L, q: -q, Q())
quad("q > 0.5", lambda L, q: q > 0.5, Q())
quad("q == p", lambda L, q, p: q == p, Q(2))
quad("q[q > 0.5]", lambda L, q: q[q > 0.5], Q())
quad("q.astype(float64)", lambda L, q: q.astype("float64"), Q())
quad("a.astype(float128)", lambda L, a: a.astype("float128"), lambda L, n: [L.asarray(U(numpy.random.default_rng(n), n))])
quad("q.sum()", lambda L, q: q.sum(), Q())
quad("q.mean()", lambda L, q: q.mean(), Q())
quad("q.std()", lambda L, q: q.std(), Q())
quad("q.max()", lambda L, q: q.max(), Q())
quad("np.cumsum(q)", lambda L, q: L.cumsum(q), Q())
quad("np.dot(q, p)", lambda L, q, p: L.dot(q, p), Q(2))
quad("Q @ P", lambda L, q, p: q @ p, Q(2, M), sizes=[n for n in MAT if n <= 100_000])
quad("np.where(q > p, q, p)", lambda L, q, p: L.where(q > p, q, p), Q(2))
quad("np.sort(q)", lambda L, q: L.sort(q), Q())
quad("np.argsort(q)", lambda L, q: L.argsort(q), Q())
quad("np.median(q)", lambda L, q: L.median(q), Q())
for _n in ("sqrt", "exp", "log", "sin", "cos", "tan", "arctan", "tanh", "floor"):
    quad(f"np.{_n}(q)", lambda L, q, _n=_n: getattr(L, _n)(q), Q())
for _n in ("power", "hypot", "arctan2", "remainder", "maximum"):
    quad(f"np.{_n}(q, p)", lambda L, q, p, _n=_n: getattr(L, _n)(q, p), Q(2))


# ---------------------------------------------------------------- what is not timed
TYPES = "a type or class: nothing to time"
CONST = "a constant"
PRINT = "printing and formatting"
CONFIG = "configuration or state"
IO = "file I/O"
DTYPE = "a question about dtypes, not arrays"
ATTR = "an attribute of the array, read without computing"
MODULE = "a submodule; its functions are timed under its own name"
PART = "a submodule; its most used functions are timed in their own group, not all of them"
LEGACY = "a submodule of legacy wrappers (numpy.char, numpy.rec, numpy.lib); not timed"

SKIP_TOP = {
    **dict.fromkeys(["e", "euler_gamma", "inf", "nan", "newaxis", "pi", "False_", "True_", "ScalarType", "sctypeDict",
                     "typecodes", "little_endian", "index_exp", "s_"], CONST),
    **dict.fromkeys(["bool", "bool_", "byte", "cdouble", "complex128", "complex64", "complexfloating", "csingle", "double",
                     "dtype", "float128", "float16", "float32", "float64", "floating", "generic", "half", "inexact", "int16", "int32",
                     "int64", "int8", "intc", "integer", "intp", "long", "longlong", "number", "short", "signedinteger",
                     "single", "ubyte", "ufunc", "uint16", "uint32", "uint64", "uint8", "uintc", "uintp", "ulong",
                     "ulonglong", "unsignedinteger", "ushort", "finfo", "iinfo", "int_", "uint", "bytes_", "character",
                     "datetime64", "flexible", "str_", "timedelta64", "void", "busdaycalendar", "ndarray", "recarray",
                     "record"], TYPES),
    **dict.fromkeys(["can_cast", "isdtype", "issubdtype", "promote_types", "result_type", "isscalar", "iterable",
                     "common_type", "min_scalar_type", "mintypecode", "typename", "datetime_data"], DTYPE),
    **dict.fromkeys(["array2string", "array_repr", "array_str", "base_repr", "binary_repr", "format_float_positional",
                     "format_float_scientific", "get_printoptions", "printoptions", "set_printoptions"], PRINT),
    **dict.fromkeys(["errstate", "geterr", "geterrcall", "seterr", "seterrcall", "getbufsize", "setbufsize",
                     "show_config", "show_runtime"], CONFIG),
    **dict.fromkeys(["fromfile", "fromregex", "genfromtxt", "load", "loadtxt", "save", "savetxt", "savez", "savez_compressed"], IO),
    **dict.fromkeys(["exceptions", "fft", "linalg", "polynomial", "random", "testing"], MODULE),
    **dict.fromkeys(["strings", "ma"], PART),
    **dict.fromkeys(["char", "rec", "lib"], LEGACY),
}
SKIP_LINALG = {"LinAlgError": TYPES}
SKIP_RANDOM = {
    **dict.fromkeys(["BitGenerator", "Generator", "MT19937", "PCG64", "RandomState", "SeedSequence"], TYPES),
    **dict.fromkeys(["get_bit_generator", "get_state", "seed", "set_bit_generator", "set_state"], CONFIG),
}
SKIP_GENERATOR = {"bit_generator": ATTR, "spawn": CONFIG}
SKIP_METHODS = {
    **dict.fromkeys(["T", "base", "data", "dtype", "flags", "imag", "itemsize", "mT", "nbytes", "ndim", "real", "shape",
                     "size", "strides", "device"], ATTR),
    "setflags": CONFIG, "tofile": IO,
}


def _has(obj, name):
    try:
        return hasattr(obj, name)
    except Exception:  # an attribute that raises when read, such as mT on a 1-d array
        return True


def _shared(a, b):
    return sorted(n for n in dir(a) if not n.startswith("_") and _has(b, n))


def coverage(numers):
    """Every name numers shares with NumPy, as {"timed": {...}, "aliases": {...}, "skipped": {...}, "missing": [...]}."""
    timed_text = " ".join(c.name for c in CASES)
    out = {"timed": {}, "aliases": {}, "skipped": {}, "missing": []}

    def place(prefix, name, obj, skip, pattern):
        full = f"{prefix}{name}"
        if name in skip:
            out["skipped"][full] = skip[name]
        elif any(p in timed_text for p in pattern(name)):
            out["timed"][full] = True
        else:
            out["missing"].append(full)

    timed_by_id = {id(getattr(numers, n)): n for n in _shared(numers, numpy) if f"np.{n}(" in timed_text}
    for name in _shared(numers, numpy):
        obj = getattr(numers, name)
        if callable(obj) and name not in SKIP_TOP and f"np.{name}(" not in timed_text and id(obj) in timed_by_id:
            out["aliases"][f"np.{name}"] = f"np.{timed_by_id[id(obj)]}"  # the same function, timed under that name
            continue
        place("np.", name, obj, SKIP_TOP, lambda n: (f"np.{n}(", f"np.{n}["))
    for name in _shared(numers.linalg, numpy.linalg):
        place("np.linalg.", name, None, SKIP_LINALG, lambda n: (f"np.linalg.{n}(",))
    for name in _shared(numers.fft, numpy.fft):
        place("np.fft.", name, None, {}, lambda n: (f"np.fft.{n}(",))
    for name in _shared(numers.random, numpy.random):
        place("np.random.", name, None, SKIP_RANDOM, lambda n: (f"np.random.{n}(",))
    g, h = numers.random.default_rng(0), numpy.random.default_rng(0)
    for name in _shared(g, h):
        place("Generator.", name, None, SKIP_GENERATOR, lambda n: (f"rng.{n}(",))
    a = numers.asarray(numpy.zeros((2, 2)))
    for name in _shared(a, numpy.zeros((2, 2))):
        place("Array.", name, None, SKIP_METHODS, lambda n: (f".{n}(", f".{n}["))
    return out


def register_ufuncs(numers):
    """One case per ufunc, under its own name (``absolute``, not its alias ``abs``)."""
    names, seen = [], set()
    for n in _shared(numers, numpy):
        u = getattr(numers, n)
        if isinstance(u, numers.ufunc) and id(u) not in seen:
            seen.add(id(u))
            name = u.__name__ if hasattr(numpy, u.__name__) else n
            if name not in OWN_INPUTS:
                names.append(name)
    add_ufuncs(names, {n: getattr(numers, n).nin for n in names})
