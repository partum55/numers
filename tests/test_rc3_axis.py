"""Axes of 0-d arrays in reductions, and the bool loops of integer ufuncs, as in NumPy."""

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
