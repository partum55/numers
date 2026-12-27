"""Operators of scalars, whose plain cases skip the ufunc machinery, against NumPy: values, types and warnings."""

import itertools
import operator
import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

BINARY = [operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv, operator.mod, operator.pow,
          operator.and_, operator.or_, operator.xor, operator.eq, operator.ne, operator.lt, operator.le, operator.gt,
          operator.ge]
UNARY = [operator.neg, operator.pos, operator.abs]
TYPES = ["float64", "float32", "float16", "int8", "uint8", "int16", "int32", "int64", "uint64", "bool", "complex128"]
VALUES = [0, 1, -1, 2, 3.7, -0.0, 0.1, 1e300, 1e-300, 5e-324, 100, 200, 2**24 + 1, 2**62, float("inf"), float("nan")]


def scalars(np_):
    """The values as every type that holds them, and as Python numbers."""
    made = []
    for v in VALUES:
        made.append(v)
        for name in TYPES:
            whole = name.startswith(("int", "uint"))
            if whole and (v != v or v in (float("inf"),) or v != int(v) or not np.iinfo(name).min <= v <= np.iinfo(name).max):
                continue
            with warnings.catch_warnings(), np_.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                made.append(getattr(np_, name)(int(v) if whole else v))
    return made


def outcome(f, *args):
    """The type and the bits of the result or the exception, and the kinds of floating-point errors reported."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            r = f(*args)
        except Exception as e:
            kind = next(c for c in type(e).__mro__ if c.__module__ == "builtins").__name__
            return "raises", kind, []
    text = "nan" if r != r else repr(r).replace("np.", "").replace("numers.", "")
    return type(r).__name__, text, sorted({str(w.message).split(" encountered")[0] for w in seen})


OURS, THEIRS = scalars(nr), scalars(np)


@pytest.mark.parametrize("f", BINARY, ids=lambda f: f.__name__)
def test_binary_operators_are_the_ufuncs(f):
    """The quick path gives what the ufunc gives, whatever that is."""
    ufunc = {"add": "add", "sub": "subtract", "mul": "multiply", "truediv": "divide", "floordiv": "floor_divide",
             "mod": "remainder", "pow": "power", "and_": "bitwise_and", "or_": "bitwise_or", "xor": "bitwise_xor",
             "eq": "equal", "ne": "not_equal", "lt": "less", "le": "less_equal", "gt": "greater", "ge": "greater_equal"}
    call = getattr(nr, ufunc[f.__name__])
    for a, b in itertools.product(OURS, OURS):
        if not (isinstance(a, nr.generic) or isinstance(b, nr.generic)):
            continue
        got, want = outcome(f, a, b), outcome(call, a, b)
        assert got[:2] == want[:2], (a, b)


@pytest.mark.parametrize("f", BINARY, ids=lambda f: f.__name__)
def test_binary_operators_are_numpys(f):
    wrong = []
    for (a, x), (b, y) in itertools.product(zip(OURS, THEIRS, strict=True), repeat=2):
        if not (isinstance(a, nr.generic) or isinstance(b, nr.generic)):
            continue
        if {type(x), type(y)} & {np.complex128, np.float16, np.bool}:  # these always take the ufunc
            continue
        got, want = outcome(f, a, b), outcome(f, x, y)
        # Powers of floats may differ from the C library's in the last digit.
        if got != want and not (f is operator.pow and got[::2] == want[::2] and f(a, b) == pytest.approx(f(x, y), rel=5e-16)):
            wrong.append((x, y, got, want))
    assert not wrong, (len(wrong), wrong[:8])


@pytest.mark.parametrize("f", UNARY, ids=lambda f: f.__name__)
def test_unary_operators_are_numpys(f):
    for a, x in zip(OURS, THEIRS, strict=True):
        if isinstance(a, nr.generic):
            assert outcome(f, a) == outcome(f, x), a


def test_errstate_still_counts():
    x = nr.float64(1e300)
    with nr.errstate(over="raise"), pytest.raises(FloatingPointError):
        x * x
    with nr.errstate(under="raise"), pytest.raises(FloatingPointError):
        nr.float64(1e-300) * nr.float64(1e-300)
    with nr.errstate(divide="raise"), pytest.raises(FloatingPointError):
        x / 0
    with pytest.warns(RuntimeWarning, match="overflow encountered in scalar add"):
        assert nr.int8(100) + nr.int8(100) == -56


def test_other_operands_have_their_say():
    class Mine(nr.float64):
        pass

    class Refuses:
        __array_ufunc__ = None

        def __rmul__(self, other):
            return "mine"

    assert type(Mine(2.0) * 3.0) is nr.float64 and Mine(2.0) * 3.0 == 6
    assert nr.float64(2.0) * Refuses() == "mine"
    assert type(nr.float64(2.0) * nr.arange(3)) is nr.Array
    assert [1] * nr.int64(2) == [1, 1] and nr.int64(2) * "a" == "aa"
    assert nr.float64(1) != None and nr.float64(1) != "a"
    assert (nr.float64(1) < 2) is nr.True_
