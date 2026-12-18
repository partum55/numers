"""genfromtxt(dtype=None) against NumPy."""

import io
import warnings

import pytest

import numers as nr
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
    ("1 2.5\n3 4", {}), ("1 nan\n3 4", {}), ("a 1", {}), ("0x10 1", {}), ("1__0 2", {}),
    ("99999999999999999999 1", {}), (",\n,", {"delimiter": ","}), ("true,\n,false", {"delimiter": ","}),
    ("true, false", {"delimiter": ","}), ("1 2\n3.5 4", {"skip_footer": 1}),
    ("1 2", {"converters": {0: lambda s: float(s)}}), ("1 2", {"converters": {0: lambda s: "a"}}),
])
def test_genfromtxt_structured(text, kw):
    """Where NumPy makes a structured array, numers has none to make, so it says so."""
    assert np.genfromtxt(io.StringIO(text), dtype=None, **kw).dtype.names is not None
    with pytest.raises(NotImplementedError, match="structured"):
        nr.genfromtxt(io.StringIO(text), dtype=None, **kw)


def test_genfromtxt_empty():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert np.genfromtxt(io.StringIO("# c\n"), dtype=None).dtype.names == ()
    with pytest.raises(NotImplementedError, match="structured"):
        nr.genfromtxt(io.StringIO("# c\n"), dtype=None)
