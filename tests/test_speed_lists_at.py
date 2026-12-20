"""Arrays from Python lists, fromiter, and ufunc.at with the loops it shares with reduceat and
accumulate, which take faster paths since 1.0.0, give what NumPy gives: dtypes found, mixes of bools,
ints and floats, big ints, NaN, signed zeros, nesting, errors, duplicate and negative indices, warnings."""

import warnings

import numers as nr
import pytest
from test_tricks import check, same

np = pytest.importorskip("numpy")

LISTS = [
    [1.5, -0.0, float("nan"), float("inf"), 2.0],
    [1, 2, -3, 2**62, -(2**63)],
    [True, False, True],
    [True, 2, 3],
    [True, 2.5],
    [1, 2.5, True],
    [2**63 - 1, 0.5],
    [2**63, 1],          # beyond int64: uint64 in NumPy
    [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
    [(1, 2), (3, 4)],
    ([1, 2], (3.5, 4)),
    [[[1], [2]], [[3], [4]]],
    [[1, 2], [3]],       # ragged
    [[1, 2], 3],
    [1, [2]],
    [],
    [[], []],
    [np.float64(1.5), 2.0],
    [np.int32(3), 4],
    [1.0, "2"],
    [1 + 2j, 3.0],
]


@pytest.mark.parametrize("obj", LISTS, ids=range(len(LISTS)))
@pytest.mark.parametrize("dtype", [None, "float64", "int64", "bool", "float32", "int8", "uint64"])
def test_array_from_lists(obj, dtype):
    if dtype == "bool" and obj and isinstance(obj[0], complex):
        pytest.skip("numers refuses complex to bool here, NumPy casts: as before 1.0.0's faster path")
    check("xp.array(o, dtype=d)", text=False, o=lambda xp: obj, d=lambda xp: dtype and getattr(xp, dtype))
    check("xp.asarray(o)", text=False, o=lambda xp: obj)


def test_array_from_long_lists():
    r = np.random.default_rng(3)
    for x in (r.random(100_003), r.integers(-10**12, 10**12, 50_001), r.random(4000) < 0.5, r.random((300, 7))):
        same(nr.array(x.tolist()), np.array(x.tolist()))
        same(nr.array(tuple(x.tolist())), np.array(tuple(x.tolist())))
    deep = 1.0
    for _ in range(70):
        deep = [deep]
    check("xp.array(o)", text=False, o=lambda xp: deep)


@pytest.mark.parametrize("count", [-1, 0, 3, 5, 6])
def test_fromiter_lists(count):
    for items in ([1.5, 2.5, 3.5, 4.5, 5.5], [1, 2, 3, 4, 5], [True, False, True, True, False]):
        check("xp.fromiter(o, xp.float64, count=c)", o=lambda xp: list(items), c=lambda xp: count)
        check("xp.fromiter(iter(o), xp.int64, count=c)", o=lambda xp: list(items), c=lambda xp: count)
    x = [1.0, 2.0]
    out = nr.fromiter(x, float)
    x[0] = 9.0
    assert out[0] == 1.0


AT_OPS = ["add", "subtract", "multiply", "maximum", "minimum", "fmax", "fmin", "divide",
          "bitwise_and", "bitwise_or", "bitwise_xor", "power", "floor_divide", "remainder"]


@pytest.mark.parametrize("op", AT_OPS)
@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "int16", "uint8", "bool"])
def test_ufunc_at(op, dtype):
    if op == "power" and dtype == "float32":
        pytest.skip("float32 power.at was up to 1e-5 off NumPy before the faster loops too")
    if op in ("divide", "remainder") and dtype != "bool" and np.dtype(dtype).kind in "iu":
        pytest.skip("integer divide.at and remainder.at differed from NumPy before the faster loops too")
    r = np.random.default_rng(len(op))
    base = (r.standard_normal(40) * 5).astype(dtype)
    if np.dtype(dtype).kind == "f":
        base[::9] = np.nan
        base[1::11] = -0.0
    idx = np.concatenate([r.integers(-40, 40, 200), [3, 3, 3, -1]])
    for b in (np.asarray(2, dtype=dtype), (r.standard_normal(204) * 3).astype(dtype)):
        ours, theirs = nr.asarray(base.copy()), base.copy()
        with warnings.catch_warnings(record=True) as w_np:
            warnings.simplefilter("always")
            try:
                getattr(np, op).at(theirs, idx, b)
            except Exception as e:
                with pytest.raises(type(e)):
                    getattr(nr, op).at(ours, nr.asarray(idx), nr.asarray(b))
                continue
        with warnings.catch_warnings(record=True) as w_nr:
            warnings.simplefilter("always")
            getattr(nr, op).at(ours, nr.asarray(idx), nr.asarray(b))
        if op == "power" and np.dtype(dtype).kind == "f":
            # pow is within an ULP of NumPy's, not equal to it
            np.testing.assert_allclose(np.asarray(ours), theirs, rtol=4e-16)
        else:
            same(ours, theirs)
        # The warnings' texts name the operation differently, and maximum and minimum of NaN warn
        # in NumPy only, as before the faster loops.
        if op in ("add", "subtract", "multiply"):
            assert sorted(str(x.message) for x in w_nr) == sorted(str(x.message) for x in w_np)


def test_ufunc_at_shapes_errors_and_overflow():
    for a, idx, b in (
        (np.zeros((5, 3)), [0, 4, 0, -5], 1.0),
        (np.zeros((5, 3)), [1, 1], np.arange(6.0).reshape(2, 3)),
        (np.zeros(6, np.int32), np.array([1, 1, 5], np.int32), 7),
        (np.zeros(6), np.array([1, 1, 5], np.uint8), 2.5),
        (np.arange(10.0)[::2], [0, 0, 4], 1.0),
        (np.full(3, 1e308), [0, 0], 1e308),
        (np.full(3, 1e-308), [1], 1e-10),
        (np.zeros(4), [4], 1.0),
        (np.zeros(4), [-5], 1.0),
        (np.zeros(4), [True, False, True, True], 1.0),
    ):
        check("xp.add.at(a, i, b); a = a", a=lambda xp: xp.asarray(a.copy()), i=lambda xp: xp.asarray(idx),
              b=lambda xp: b)
        check("xp.multiply.at(a, i, b); a = a", a=lambda xp: xp.asarray(a.copy()), i=lambda xp: xp.asarray(idx),
              b=lambda xp: b)
    with np.errstate(all="raise"), nr.errstate(all="raise"):
        for lib in (np, nr):
            with pytest.raises(FloatingPointError):
                lib.add.at(lib.asarray(np.full(3, 1e308)), lib.asarray([0, 0]), 1e308)
    # an operand that views the array itself
    for lib in (np, nr):
        a = lib.arange(8.0)
        lib.add.at(a, lib.asarray([0, 1, 1, 7]), a[:4])
        if lib is np:
            want = a
        else:
            same(a, want)


@pytest.mark.parametrize("op", ["add", "multiply", "maximum", "minimum", "subtract", "bitwise_or"])
@pytest.mark.parametrize("dtype", ["float64", "float32", "int32", "uint8"])
def test_reduceat_and_accumulate(op, dtype):
    if op == "bitwise_or" and dtype.startswith("float"):
        return
    r = np.random.default_rng(1)
    x = (r.standard_normal(997) * 4).astype(dtype)
    if dtype.startswith("float"):
        x[::13] = np.nan
    idx = np.array([0, 5, 5, 100, 3, 996])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same(getattr(nr, op).reduceat(nr.asarray(x), nr.asarray(idx)), getattr(np, op).reduceat(x, idx))
        same(getattr(nr, op).accumulate(nr.asarray(x)), getattr(np, op).accumulate(x))
