"""genfromtxt(dtype=None) and assignment of nested sequences, against NumPy."""

import io
import warnings

import numers as nr
import pytest
from test_tricks import check

np = pytest.importorskip("numpy")

D = "__import__('io').StringIO"


@pytest.mark.parametrize("text, kw", [
    ("1 2\n3 4", ""), ("1.5 2.5\n3 4.5", ""), ("TRUE false\ntRuE FALSE", ""), ("1j 2j\n(1-2j) 3", ""),
    ("1_000 +2\n-3 4", ""), ("nan Infinity\n-inf 1e3", ""), ("5", ""), ("1 2", ", ndmin=2"),
    ("1,,3\n4,5,6", ", delimiter=','"), ("1,,3\n4,5,6", ", delimiter=',', filling_values=0"),
    ("1,,3\n4,5,6", ", delimiter=',', filling_values=0.5"), ("1.5,\n2.5,", ", delimiter=','"),
    ("1,\n2,", ", delimiter=',', filling_values=7"), ("1,true\n2,", ", delimiter=','"),
    ("1,N/A\n2,3", ", delimiter=',', missing_values='N/A'"), ("1j,2j\n,2", ", delimiter=','"),
    (" 1, 2\n 3, 4", ", delimiter=','"), ("1 2.5\n3 4", ", usecols=0"), ("x 2.5\n3 4\n5 6", ", skip_header=1"),
    ("1 2\n3 4", ", skip_footer=1"), ("# c\n1 2 # d\n3 4", ""), ("1 2\n3 4", ", converters={0: lambda s: int(s) * 2}"),
    ("1 2\n3 4", ", converters={0: lambda s: 2.5 if s == '3' else 1}"),
    ("1,2\n,4", ", delimiter=',', converters={0: lambda s: int(s or 9)}"),
    ("1,\n2,3", ", delimiter=',', filling_values=float('nan')"),
    ("1,\n2,3", ", delimiter=',', filling_values=float('inf')"),
    ("1,2\n3,x", ", delimiter=',', converters={1: lambda s: int(s)}"),
])
def test_genfromtxt_infers(text, kw):
    check(f"xp.genfromtxt({D}({text!r}), dtype=None{kw})", text=False)


@pytest.mark.parametrize("text, kw", [
    ("1 2.5\n3 4", {}), ("1 nan\n3 4", {}), ("a 1", {}), ("1__0 2", {}),
    ("99999999999999999999 1", {}), (",\n,", {"delimiter": ","}), ("true,\n,false", {"delimiter": ","}),
    ("true, false", {"delimiter": ","}), ("1 2\n3.5 4", {"skip_footer": 1}),
    ("1 2", {"converters": {0: lambda s: float(s)}}),
])
def test_genfromtxt_structured(text, kw):
    """Where the columns differ NumPy makes records, and so does numers."""
    want = np.genfromtxt(io.StringIO(text), dtype=None, **kw)
    assert want.dtype.names is not None
    got = nr.genfromtxt(io.StringIO(text), dtype=None, **kw)
    assert str(got.dtype) == str(want.dtype)
    assert repr(got.tolist()) == repr(want.tolist())


@pytest.mark.parametrize("text, kw", [("0x10 1", {}), ("1 2", {"converters": {0: lambda s: "a"}})])
def test_genfromtxt_structured_not_yet(text, kw):
    """A column of longdouble, or converters that give text: numers has neither."""
    assert np.genfromtxt(io.StringIO(text), dtype=None, **kw).dtype.names is not None
    with pytest.raises(NotImplementedError):
        nr.genfromtxt(io.StringIO(text), dtype=None, **kw)


def test_genfromtxt_empty():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert np.genfromtxt(io.StringIO("# c\n"), dtype=None).dtype.names == ()
    assert nr.genfromtxt(io.StringIO("# c\n"), dtype=None).dtype.names == ()


@pytest.mark.parametrize("key, value", [
    ("0", "[[1, 2]]"), ("0", "[[1]]"), ("0", "[[[1, 2]]]"), ("0", "((1, 2),)"), ("0", "[(1, 2)]"), ("0", "[[]]"),
    ("0", "[1, [2]]"), ("0", "[[1], [2]]"), ("0", "[[1, 2], [3, 4]]"), ("0", "[xp.array([1, 2])]"),
    ("0", "[1]"), ("0", "[1, 2]"), ("0", "xp.array([[1, 2]])"), ("0", "xp.array([[[1]]])"),
    ("xp.int64(0)", "[[1, 2]]"), ("slice(None)", "[[[1, 2]]]"), ("slice(None)", "[[[1, 2], [3, 4]]]"),
    ("slice(None)", "[[1, 2]]"), ("...", "[[[1, 2]]]"), ("(..., 0)", "[[1, 2]]"), ("(slice(1, None), 0)", "[[1]]"),
    ("(slice(None), 0)", "[[1], [2]]"), ("(0, None)", "[[1, 2]]"), ("(0, None)", "[[[1, 2]]]"),
    ("slice(0, 1)", "[[[1, 2]]]"), ("(0, 0)", "[1]"), ("(0, 0)", "[[1]]"), ("(0, 0)", "xp.array([1])"),
    ("[0]", "[[[1, 2]]]"), ("[0]", "[[[[1, 2]]]]"), ("[0, 1]", "[[[1, 2]]]"), ("(0, [0, 1])", "[[[1, 2]]]"),
    ("xp.ones((2, 2), bool)", "[[1, 2, 3, 4]]"), ("xp.ones((2, 2), bool)", "xp.array([[1]])"),
    ("xp.zeros((2, 2), bool)", "[[1]]"), ("(xp.ones((2, 2), bool),)", "[[1]]"),
    ("(xp.ones((2, 2), bool), ...)", "[[1]]"), ("xp.array([True, False])", "[[1, 2]]"),
    ("[[True, True], [True, True]]", "xp.array([[1]])"), ("True", "[[[1]]]"),
])
def test_setitem_nested(key, value):
    check(f"a = xp.zeros((2, 2)); a[{key}] = {value}")


@pytest.mark.parametrize("code", [
    "a = xp.zeros(3); a[:] = [[1, 2, 3]]", "a = xp.zeros(3); a[0] = [1]", "a = xp.zeros(()); a[...] = [[1]]",
    "a = xp.zeros(()); a[()] = [1]", "a = xp.zeros(()); a[True] = [[1]]", "a = xp.zeros(3); a[xp.ones(3, bool)] = [[1, 2, 3]]",
    "a = xp.zeros((2, 2), int); a[0] = [[1, 2]]",
])
def test_setitem_nested_other_shapes(code):
    check(code)


def test_histogramdd_with_too_many_bins():
    with pytest.raises(ValueError):
        nr.histogramdd(nr.ones((1, 10)), bins=2**10)
