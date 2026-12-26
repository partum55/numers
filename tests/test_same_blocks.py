"""Pieces of code that numers and NumPy must answer alike: the value, the dtype, the class and the warnings, or the
kind of error. `tests/data/same_blocks.txt` has the pieces, apart by lines of `--`; each sets `r`."""

import copy
import datetime
import io
import operator
import os
import pathlib
import pickle
import warnings

import numers
import numpy
import pytest

BLOCKS = pathlib.Path(__file__).with_name("data").joinpath("same_blocks.txt").read_text().split("\n--\n")


def show(r):
    if isinstance(r, tuple | list):
        return f"({', '.join(map(show, r))})"
    kind = type(r).__name__.split("DType")[0] if "dtype" in type(r).__name__.lower() else type(r).__name__
    if hasattr(r, "tolist") and hasattr(r, "dtype"):
        return f"{kind} {r.dtype}{r.shape} {r.tolist()}"
    return "dtype " + str(r) if kind != type(r).__name__ or kind == "dtype" else f"{kind} {r}"


def answer(module, code):
    names = {"np": module, "copy": copy, "datetime": datetime, "io": io, "operator": operator, "os": os,
             "pickle": pickle, "warnings": warnings}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            exec(code, names)
            result = show(names["r"])
        except Exception as e:
            result = f"!{type(e).__name__}"
    said = {f"{w.category.__name__}: {w.message}"[:100] for w in seen}
    return [result.replace("numers", "numpy").replace("Array", "ndarray"),
            *sorted(s.replace("numers", "numpy") for s in said)]


@pytest.mark.parametrize("code", BLOCKS, ids=range(len(BLOCKS)))
def test_same_answer(code):
    assert answer(numers, code) == answer(numpy, code)
