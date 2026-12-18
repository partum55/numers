"""Axes of 0-d arrays, the bool loops of integer ufuncs and reductions to float16, as in NumPy."""

import warnings

import numpy as np
import pytest

import numers as nr


def outcome(xp, call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = call(xp)
        except Exception as e:
            return type(e).__name__
    return str(r.dtype), float(r)


@pytest.mark.parametrize("axis", [None, 0, -1, 1, (), (0,), (-1,)])
@pytest.mark.parametrize("name", ["sum", "prod", "max", "min", "all", "any", "mean", "var", "std", "ptp", "nansum",
                                  "nanprod", "nanmax", "nanmin", "nanmean", "nanvar", "nanstd", "add.reduce"])
def test_axis_of_0d(name, axis):
    def call(xp):
        f = xp.add.reduce if name == "add.reduce" else getattr(xp, name)
        return f(xp.array(3.0), axis=axis)

    assert outcome(nr, call) == outcome(np, call)


@pytest.mark.parametrize("name", ["floor_divide", "remainder", "power"])
def test_bool_operands(name):
    def call(xp):
        return getattr(xp, name)(xp.array(True), xp.array(True))

    assert outcome(nr, call) == outcome(np, call)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "u1", "?"])
@pytest.mark.parametrize("name", ["sum", "prod", "mean", "var", "std"])
def test_reductions_to_float16(name, dtype):
    def call(xp):
        a = xp.array([1.1, 2.2, 3.3, 10.05, 7.0]).astype(dtype)
        return getattr(a, name)(dtype="f2")

    assert outcome(nr, call) == outcome(np, call)
