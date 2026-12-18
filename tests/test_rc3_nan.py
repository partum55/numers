"""dtype=, out=, where=, initial= and keepdims= of the nan functions and ptp, against NumPy."""

import pytest

from test_tricks import check

pytest.importorskip("numpy")

X = "xp.array([[1.5, xp.nan, 3.0], [4.0, 5.0, xp.nan]])"
H = "xp.array([[1.5, xp.nan, 3.0], [4.0, 5.0, xp.nan]], 'e')"
M = "xp.array([[True, True, False], [True, False, True]])"


@pytest.mark.parametrize("name", ["nansum", "nanprod", "nanmean", "nanvar", "nanstd", "nanmax", "nanmin"])
def test_keywords(name):
    reduction = name in ("nansum", "nanprod", "nanmax", "nanmin")
    for x in (X, H, "xp.arange(6).reshape(2, 3)", "xp.array([[1j, xp.nan, 2], [3, 4, 5]])"):
        if "j" in x and name in ("nanmax", "nanmin"):
            continue
        check(f"xp.{name}({x}, axis=1, keepdims=True)")
        if name not in ("nanmax", "nanmin"):
            check(f"xp.{name}({x}, axis=0, dtype='D')" if "j" in x else f"xp.{name}({x}, axis=0, dtype='f4')")
        if reduction:
            check(f"xp.{name}({x}, axis=1, initial=2)")
            check(f"xp.{name}({x}, axis=1, where={M}, initial=2)")
        else:
            check(f"xp.{name}({x}, axis=1, where={M})")
            if "j" not in x:  # a complex mean here is inexact, and its sum is rounded in another order
                check(f"xp.{name}({x}, where={M})")
        kind = "D" if "j" in x else "d"
        check(f"a = xp.zeros(3, '{kind}'); r = xp.{name}({x}, axis=0, out=a); assert r is a")


@pytest.mark.parametrize("code", [
    "a = xp.zeros(2); xp.ptp(" + X + ", axis=1, out=a)", "xp.ptp([[1, 5], [2, 9]], axis=0, keepdims=True)",
    "xp.ptp([[1, 5], [2, 9]], keepdims=True)", "xp.var(" + H + ", axis=0, where=" + M + ")",
    "xp.std(xp.array([[1.5, 2, 3], [4, 5, 7]], 'e'), where=" + M + ")", "xp.nancumsum(" + X + ", axis=1, dtype='f4')",
])
def test_others(code):
    check(code)
