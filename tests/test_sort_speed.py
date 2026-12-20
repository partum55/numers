"""sort, argsort and unique, which sort by radix keys since 1.0.0, give what NumPy gives: every dtype,
NaNs, signed zeros, infinities, ties, both directions, axes and lengths on each side of the kernel's cuts."""

import numers as nr
import pytest
from test_tricks import check, same

np = pytest.importorskip("numpy")

R = np.random.default_rng(11)
LENGTHS = [0, 1, 5, 256, 257, 3001, 70_001]


def values(dtype, n):
    """Values of `dtype` with many ties and, for floats, NaNs, both zeros and both infinities."""
    if dtype == "bool":
        return R.random(n) > 0.5
    if np.dtype(dtype).kind in "iu":
        info = np.iinfo(dtype)
        x = R.integers(info.min, info.max, n, dtype=dtype, endpoint=True)
        x[::3] = R.integers(0, 7, len(x[::3]))  # ties
        if n > 4:
            x[:2] = info.min, info.max
        return x
    x = (R.standard_normal(n) * 100).astype(dtype)
    x[::4] = np.round(x[::4])  # ties
    special = np.array([np.nan, -0.0, 0.0, np.inf, -np.inf, -np.nan], dtype=dtype)
    x[::7] = np.resize(special, len(x[::7]))
    return x


def data(**kw):
    return {k: (lambda xp, v=v: xp.asarray(v)) for k, v in kw.items()}


DTYPES = ["float64", "float32", "float16", "int64", "int32", "int16", "int8", "uint64", "uint32", "uint16",
          "uint8", "bool"]


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("code", [
    "xp.sort(a)", "xp.sort(a, kind='stable')", "xp.sort(a, descending=True)", "xp.argsort(a, kind='stable')",
    "xp.argsort(a, kind='stable', descending=True)", "xp.unique(a)", "tuple(xp.unique_counts(a))",
    "xp.unique(a, return_index=True, return_inverse=True, return_counts=True)", "tuple(xp.unique_all(a))",
    "tuple(xp.unique_inverse(xp.where(a == a, a, 0)))", "xp.sort(xp.unique_values(a))", "xp.unique(a, equal_nan=False)",
])
def test_sorts(code, dtype, n):
    x = values(dtype, n)
    if code == "xp.sort(a)" and dtype == "float16":
        # NumPy 2.5's float16 quicksort for AVX512_ICL processors can leave a number among the -infs
        # (on GitHub's runners, or with NPY_DISABLE_CPU_FEATURES=AVX512_SPR); its stable sort is right.
        same(nr.sort(nr.asarray(x)), np.sort(x, kind="stable"))
        return
    if dtype == "float16" and "unique" in code:
        # The same quicksort can miss a duplicate inside NumPy's unique; float32 holds every float16 exactly.
        def back(r):
            return tuple(map(back, r)) if isinstance(r, tuple) else r.astype(dtype) if r.dtype == "float32" else r
        ours = eval(code, {"xp": nr, "a": nr.asarray(x)})
        same(ours, back(eval(code, {"xp": np, "a": x.astype("float32")})))
        return
    check(code, **data(a=x))


@pytest.mark.parametrize("code", [
    "xp.sort(A, axis=0)", "xp.sort(A, axis=1)", "xp.sort(A, axis=None)", "xp.argsort(A, axis=0, kind='stable')",
    "xp.argsort(A, axis=1, kind='stable')", "xp.argsort(A.T, kind='stable')", "xp.argsort(A[::2, ::3], axis=None, kind='stable')",
    "a = A.copy(); a.sort(axis=0)", "a = A.T.copy(); a.sort()", "xp.unique(A)", "xp.unique(A, return_inverse=True)",
])
@pytest.mark.parametrize("dtype", ["float64", "int32", "uint8"])
def test_axes(code, dtype):
    check(code, **data(A=values(dtype, 600 * 300).reshape(600, 300)))


@pytest.mark.parametrize("n", [3001, 70_001, 300_001])
def test_unstable_kinds_on_distinct_values(n):
    # Without ties, NumPy's quicksort and heapsort orders are the one order.
    x = R.permutation(n).astype(float) - n / 2
    for kind in ("quicksort", "heapsort"):
        check(f"xp.argsort(a, kind='{kind}')", **data(a=x))
        check(f"xp.sort(a, kind='{kind}')", **data(a=x))


@pytest.mark.parametrize("n", [5, 300, 70_001])
def test_stable_keeps_signed_zeros_and_nans_in_place(n):
    x = np.zeros(n)
    x[1::2] = -0.0
    x[::3] = np.nan
    x[::5] = -np.nan
    ours, theirs = np.asarray(nr.sort(nr.asarray(x), kind="stable")), np.sort(x, kind="stable")
    assert ours.tobytes() == theirs.tobytes()


def test_sort_in_place_of_views():
    x = values("float64", 4000).reshape(40, 100)
    a, b = nr.asarray(x.copy()), x.copy()
    a[::3, 5:].sort(axis=1, kind="stable")
    b[::3, 5:].sort(axis=1, kind="stable")
    assert np.asarray(a).tobytes() == b.tobytes()
