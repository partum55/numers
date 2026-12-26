"""The options of `genfromtxt`, against NumPy."""
import io
import warnings

import numers as nm
import numpy as np
import pytest

O = lambda **options: options
CSV = ["1,-9,x", "2,,y"]
CASES = [
    (CSV, O(delimiter=",", missing_values="-9", filling_values=5)),
    (CSV, O(delimiter=",", missing_values="-9", filling_values=5, usemask=True)),
    (["1,-9,x"], O(delimiter=",", dtype="i4,U3,U3", missing_values=["1", "-9", "x"], usemask=True)),
    (CSV, O(delimiter=",", dtype=None, encoding="utf8", missing_values={1: "-9"}, filling_values={1: 7},
               usemask=True)),
    (["a,b", "c,"], O(delimiter=",", dtype=None, encoding="utf8")),
    (["1 2", "3 4 5", "6 7"], O(invalid_raise=False)),
    (["1 2", "3 4 5", "6 7"], {}),
    (["1.5", "2"], O(dtype=int)),
    (["1.5", "2"], O(dtype=int, loose=False)),
    (["2020-01-01,1", ",2"], O(delimiter=",", dtype="M8[D],i4")),
    (["1,2"], O(delimiter=",", dtype="i4,i4", names="a")),
    (["1,2,3"], O(delimiter=",", dtype=(int, float, int), names="a")),
    (["1,2,3"], O(delimiter=",", dtype=(int, float, int), defaultfmt="v%02i")),
    (["1,2"], O(delimiter=",", dtype="i4,i4", defaultfmt="v%02i")),
    (["12345", "67890"], O(delimiter=2)),
    (["12345", "67890"], O(delimiter=[1, 3, 1], dtype=int)),
    (["1 , a b ", "2, c"], O(delimiter=",", dtype=None, encoding="utf8", autostrip=True)),
    (["1 , a b ", "2, c"], O(delimiter=",", dtype=None, encoding="utf8")),
    (["# a b, C!, file", "1,2,3"], O(delimiter=",", names=True)),
    (["# a b, C!, file", "1,2,3"], O(delimiter=",", names=True, replace_space="", case_sensitive="lower")),
    (["# a b, C!, file", "1,2,3"], O(delimiter=",", names=True, deletechars="a", case_sensitive=False)),
    (["a,b,c", "1,2,3"], O(delimiter=",", names=True, excludelist=["b"])),
    (["a,b,c", "1,2,3", "4,5,6"], O(delimiter=",", names=True, usecols=("c", "a"))),
    (["a,b,c", "1,2,3", "4,5,6"], O(delimiter=",", names=True, usecols="c, a", dtype=None)),
    (["1 2", "3 4", "5 6"], O(max_rows=2)),
    (["1 2", "3 4", "5 6"], O(max_rows=0)),
    (["1 2", "3 4", "5 6"], O(max_rows=1, skip_footer=1)),
    (["1 2 3", "3 4 5"], O(usecols=(0, -1), filling_values={-1: 3})),
    (["1,,3", "4,5,"], O(delimiter=",", dtype=float, filling_values=[7, 8, 9], usemask=True)),
    (["1 2", "3 4"], O(converters={1: lambda s: int(s) * 10})),
    (["1 2", "3 4"], O(converters={1: lambda s: "v" + s}, encoding="utf8")),
    (["a b", "1 2", "3 4"], O(names=True, converters={"b": lambda s: float(s) / 2})),
    (["1 2", "3 4"], O(names="a,b", dtype=None, unpack=True)),
]


def run(lib, lines, options):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            out = lib.genfromtxt(list(lines), **options)
        except Exception as e:
            return type(e).__name__, str(e)
    kinds = [w.category.__name__ for w in said]
    parts = out if isinstance(out, list) else [out]
    return kinds, [(type(a).__name__, a.shape, str(a.dtype), a.tolist(),
                    a.mask.tolist() if hasattr(a, "mask") else None) for a in parts]


@pytest.mark.parametrize("lines, options", CASES, ids=range(len(CASES)))
def test_like_numpy(lines, options):
    got, want = run(nm, lines, options), run(np, lines, options)
    assert repr(got).replace("Array", "ndarray") == repr(want).replace("Array", "ndarray")


def test_max_rows_leaves_the_rest_of_the_file():
    f = io.StringIO("1 2\n3 4\n5 6\n")
    assert nm.genfromtxt(f, max_rows=2).tolist() == [[1, 2], [3, 4]]
    assert nm.genfromtxt(f).tolist() == [5, 6]


@pytest.mark.parametrize("column", [2, -3])
def test_a_converter_of_no_column(column):
    for xp in (nm, np):
        with pytest.raises(IndexError):
            xp.genfromtxt(["1,2"], delimiter=",", converters={column: float})
