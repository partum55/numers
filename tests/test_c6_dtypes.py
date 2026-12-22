"""Strings, datetimes, timedeltas, void and structured dtypes against NumPy.

``test_sweep`` is the safety net: it calls the public functions with arrays of each of these dtypes, and
each call must give NumPy's result or raise. What works today is listed in ``MUST_WORK``; add to it as more does.
"""

import copy
import datetime as dt
import io
import pickle
import re

import numers
import numpy
import pytest

RECORD = [("a", "i4"), ("b", "f8"), ("c", "U2")]
ALIGNED = numpy.dtype([("x", "i1"), ("y", "f8", (2,)), ("z", [("p", "i2"), ("q", "S3")])], align=True)

SAMPLES = {
    "U": numpy.array([["a", "bcd", ""], ["it's", "\xe9\n", "a"]]),
    "S": numpy.array([[b"a", b"bcd", b""], [b"it's", b"\xff\n", b"a"]]),
    "M8": numpy.array([["2020-01-02", "NaT", "1969-12-31"], ["0001-01-01", "2020-02-29", "1970-01-01"]], "M8[D]"),
    "M8us": numpy.array([["2020-01-02T03:04:05.678", "NaT", "1969-12-31"], ["2000", "2001", "1970"]], "M8[us]"),
    "m8": numpy.array([[1, -22, 0], [3, 4, 1]], "m8[s]"),
    "m8nat": numpy.array([["NaT", 2, 1], [3, 4, 5]], "m8[25ms]"),
    "V": numpy.array([[b"abc", b"\x00\xff", b""], [b"1", b"22", b"abc"]], "V3"),
    "record": numpy.array([[(1, 2.5, "ab"), (30, 4, "c"), (0, 0, "")], [(1, -1, "x"), (2, 1e20, "y"), (3, 3, "z")]],
                          RECORD),
    "aligned": numpy.array([[(1, (2, 3), (4, b"ab")), (0, 0, (0, b"")), (5, (6, 7), (8, b"c"))]] * 2, ALIGNED),
}
params = pytest.mark.parametrize("name", SAMPLES)


def same(ours, theirs):
    """Whether a result of numers is the one of NumPy: values, dtype and shape."""
    if isinstance(theirs, (tuple, list)):
        return isinstance(ours, (tuple, list)) and len(ours) == len(theirs) and all(map(same, ours, theirs))
    if isinstance(theirs, (numpy.ndarray, numpy.generic)):
        if not isinstance(ours, (numers.Array, numers.generic)):
            return False
        ours, theirs = numpy.asarray(ours.__array__()), numpy.asarray(theirs)
        if ours.dtype != theirs.dtype or ours.shape != theirs.shape:
            return False
        if theirs.dtype.names is None:
            return ours.tobytes() == theirs.tobytes() if theirs.dtype.kind in "SUVMm" else \
                numpy.array_equal(ours, theirs, equal_nan=theirs.dtype.kind in "fc")
        return all(same(numers.asarray(ours[n].copy()), theirs[n]) for n in theirs.dtype.names)
    if isinstance(theirs, numpy.dtype):
        return theirs == ours
    return type(ours) is type(theirs) and (ours == theirs or ours != ours and theirs != theirs)


# One call per public function: ``f(np, a)`` with ``a`` a 2-d array of 2 rows and 3 columns.
CALLS = {
    "copy": lambda np, a: a.copy(),
    "copy F": lambda np, a: a.copy("F"),
    "T": lambda np, a: a.T.copy(),
    "reshape": lambda np, a: a.reshape(3, 2),
    "reshape F": lambda np, a: a.reshape((3, 2), order="F"),
    "ravel": lambda np, a: a.T.ravel(),
    "flatten F": lambda np, a: a.flatten("F"),
    "row": lambda np, a: a[1],
    "element": lambda np, a: a[0, 1],
    "slice": lambda np, a: a[::-1, ::2],
    "fancy": lambda np, a: a[[1, 0, 1]],
    "fancy pairs": lambda np, a: a[[1, 0, 1], [2, 0, 0]],
    "mask": lambda np, a: a[np.array([[True, False, True], [False, True, True]])],
    "mask rows": lambda np, a: a[np.array([False, True])],
    "newaxis": lambda np, a: a[:, None, 1:],
    "flat": lambda np, a: a.T.flat[3],
    "flat slice": lambda np, a: a.T.flat[1:5],
    "take": lambda np, a: np.take(a, [0, 2, 2], axis=1),
    "take flat": lambda np, a: np.take(a, [[5, 0], [1, 1]]),
    "take_along_axis": lambda np, a: np.take_along_axis(a, np.array([[2, 1], [0, 0]]), 1),
    "compress": lambda np, a: np.compress([True, False, True], a, axis=1),
    "extract": lambda np, a: np.extract([[True, False, False], [False, False, True]], a),
    "concatenate": lambda np, a: np.concatenate([a, a[:1]]),
    "concatenate 1": lambda np, a: np.concatenate([a, a[:, :2]], axis=1),
    "stack": lambda np, a: np.stack([a, a], axis=2),
    "vstack": lambda np, a: np.vstack([a, a[0]]),
    "hstack": lambda np, a: np.hstack([a, a]),
    "dstack": lambda np, a: np.dstack([a, a]),
    "column_stack": lambda np, a: np.column_stack([a[0], a[1]]),
    "append": lambda np, a: np.append(a, a[0]),
    "insert": lambda np, a: np.insert(a, 1, a[:, 0], axis=1),
    "delete": lambda np, a: np.delete(a, 1, axis=1),
    "tile": lambda np, a: np.tile(a, (2, 2)),
    "repeat": lambda np, a: np.repeat(a, [1, 0, 2], axis=1),
    "roll": lambda np, a: np.roll(a, 1, axis=1),
    "roll flat": lambda np, a: np.roll(a, 2),
    "flip": lambda np, a: np.flip(a).copy(),
    "rot90": lambda np, a: np.rot90(a).copy(),
    "resize": lambda np, a: np.resize(a, (3, 3)),
    "broadcast_to": lambda np, a: np.broadcast_to(a[0], (2, 3)).copy(),
    "expand_dims": lambda np, a: np.expand_dims(a, 1),
    "split": lambda np, a: np.split(a, 3, axis=1),
    "block": lambda np, a: np.block([[a, a]]),
    "diag": lambda np, a: np.diag(a[0]),
    "diagonal": lambda np, a: np.diagonal(a).copy(),
    "zeros_like": lambda np, a: np.zeros_like(a),
    "empty_like": lambda np, a: np.empty_like(a).shape,
    "ones_like": lambda np, a: np.ones_like(a),
    "full_like": lambda np, a: np.full_like(a, a[0, 0]),
    "meshgrid": lambda np, a: list(np.meshgrid(a[0], a[1, :2])),
    "tolist": lambda np, a: a.tolist(),
    "item": lambda np, a: a.item(1),
    "tobytes": lambda np, a: a.tobytes(),
    "repr": lambda np, a: repr(a),
    "str": lambda np, a: str(a),
    "element str": lambda np, a: [str(x) for x in a.ravel()],
    "element repr": lambda np, a: [repr(x).replace("numers.", "np.") for x in a.ravel()],
    "byteswap": lambda np, a: a.byteswap().tobytes(),
    "where": lambda np, a: np.where([True, False, True], a, a[::-1]),
    "choose": lambda np, a: np.choose([0, 1, 0], [a[0], a[1]]),
    "select": lambda np, a: np.select([np.array([True, False, False]), np.array([True, True, False])], [a[0], a[1]], a[0, 0]),
    "nonzero": lambda np, a: a.nonzero(),
    "count_nonzero": lambda np, a: np.count_nonzero(a),
    "argwhere": lambda np, a: np.argwhere(a),
    "astype bool": lambda np, a: a.astype(bool),
    "astype str": lambda np, a: a.astype("U"),
    "astype bytes": lambda np, a: a.astype("S"),
    "astype int": lambda np, a: a.astype("i8"),
    "astype float": lambda np, a: a.astype("f8"),
    "astype void": lambda np, a: a.astype("V8"),
    "astype M8": lambda np, a: a.astype("M8[s]"),
    "astype m8": lambda np, a: a.astype("m8[ms]"),
    "sort": lambda np, a: np.sort(a, axis=1),
    "argsort": lambda np, a: np.argsort(a, axis=1, kind="stable"),
    "partition": lambda np, a: np.partition(a, 1, axis=1)[:, 1],
    "searchsorted": lambda np, a: np.searchsorted(a[0, :1], a[1]),
    "lexsort": lambda np, a: np.lexsort((a[0], a[1])),
    "unique": lambda np, a: np.unique(a),
    "unique all": lambda np, a: np.unique(a, True, True, True),
    "isin": lambda np, a: np.isin(a, a[0]),
    "union1d": lambda np, a: np.union1d(a[0], a[1]),
    "intersect1d": lambda np, a: np.intersect1d(a[0], a[1]),
    "setdiff1d": lambda np, a: np.setdiff1d(a[0], a[1]),
    "setxor1d": lambda np, a: np.setxor1d(a[0], a[1]),
    "array_equal": lambda np, a: np.array_equal(a, a),
    "array_equiv": lambda np, a: np.array_equiv(a, a),
    "allclose": lambda np, a: np.allclose(a, a),
    "isclose": lambda np, a: np.isclose(a, a),
    "equal": lambda np, a: a == a[0],
    "not_equal": lambda np, a: a != a[0],
    "less": lambda np, a: a < a[0],
    "less_equal": lambda np, a: a <= a[0],
    "add": lambda np, a: a + a[0],
    "subtract": lambda np, a: a - a[0],
    "multiply": lambda np, a: a * 2,
    "divide": lambda np, a: a / 2,
    "floor_divide": lambda np, a: a // 2,
    "divide self": lambda np, a: a / a[0],
    "remainder": lambda np, a: a % a[0],
    "divmod": lambda np, a: np.divmod(a, a[0]),
    "power": lambda np, a: a ** 2,
    "add int": lambda np, a: a + 1,
    "add float": lambda np, a: a + 1.5,
    "add ints": lambda np, a: a + np.array([1, 2, 3]),
    "equal int": lambda np, a: a == 1,
    "negative": lambda np, a: -a,
    "absolute": lambda np, a: np.abs(a),
    "sign": lambda np, a: np.sign(a),
    "sqrt": lambda np, a: np.sqrt(a),
    "isnan": lambda np, a: np.isnan(a),
    "isfinite": lambda np, a: np.isfinite(a),
    "maximum": lambda np, a: np.maximum(a, a[0]),
    "fmin": lambda np, a: np.fmin(a, a[0]),
    "logical_not": lambda np, a: np.logical_not(a),
    "matmul": lambda np, a: a @ a.T,
    "dot": lambda np, a: np.dot(a, a.T),
    "inner": lambda np, a: np.inner(a, a),
    "outer": lambda np, a: np.outer(a[0], a[1]),
    "einsum": lambda np, a: np.einsum("ij->ji", a),
    "kron": lambda np, a: np.kron(a, a),
    "cross": lambda np, a: np.cross(a[0], a[1]),
    "sum": lambda np, a: a.sum(),
    "sum axis": lambda np, a: a.sum(axis=0),
    "prod": lambda np, a: a.prod(),
    "cumsum": lambda np, a: a.cumsum(),
    "cumprod": lambda np, a: a.cumprod(),
    "mean": lambda np, a: a.mean(),
    "var": lambda np, a: a.var(),
    "std": lambda np, a: a.std(),
    "max": lambda np, a: a.max(),
    "min axis": lambda np, a: a.min(axis=1),
    "ptp": lambda np, a: np.ptp(a),
    "any": lambda np, a: a.any(),
    "all": lambda np, a: a.all(),
    "argmax": lambda np, a: a.argmax(),
    "argmin": lambda np, a: a.argmin(axis=1),
    "median": lambda np, a: np.median(a),
    "quantile": lambda np, a: np.quantile(a, 0.5),
    "average": lambda np, a: np.average(a),
    "nansum": lambda np, a: np.nansum(a),
    "nanmax": lambda np, a: np.nanmax(a),
    "nanmean": lambda np, a: np.nanmean(a),
    "clip": lambda np, a: np.clip(a, a[0, 0], a[0, 2]),
    "round": lambda np, a: a.round(),
    "real": lambda np, a: a.real,
    "imag": lambda np, a: a.imag,
    "conj": lambda np, a: a.conj(),
    "diff": lambda np, a: np.diff(a),
    "ediff1d": lambda np, a: np.ediff1d(a),
    "gradient": lambda np, a: np.gradient(a[0]),
    "trapezoid": lambda np, a: np.trapezoid(a),
    "interp": lambda np, a: np.interp([0.5], [0, 1, 2], a[0]),
    "convolve": lambda np, a: np.convolve(a[0], a[1]),
    "cov": lambda np, a: np.cov(a),
    "histogram": lambda np, a: np.histogram(a),
    "digitize": lambda np, a: np.digitize(a[0], a[1]),
    "bincount": lambda np, a: np.bincount(a[0]),
    "nan_to_num": lambda np, a: np.nan_to_num(a),
    "pad": lambda np, a: np.pad(a, 1),
    "pad edge": lambda np, a: np.pad(a, 1, mode="edge"),
    "trim_zeros": lambda np, a: np.trim_zeros(a[0]),
    "tril": lambda np, a: np.tril(a),
    "trace": lambda np, a: np.trace(a),
    "vander": lambda np, a: np.vander(a[0]),
    "packbits": lambda np, a: np.packbits(a),
    "fft": lambda np, a: np.fft.fft(a),
    "norm": lambda np, a: np.linalg.norm(a),
    "svd": lambda np, a: np.linalg.svd(a),
    "det": lambda np, a: np.linalg.det(a[:, :2]),
    "polyfit": lambda np, a: np.polyfit(a[0], a[1], 1),
    "arange": lambda np, a: np.arange(a[0, 0], a[0, 2]),
    "linspace": lambda np, a: np.linspace(a[0, 0], a[0, 2], 3),
    "min_scalar_type": lambda np, a: np.min_scalar_type(a),
    "result_type": lambda np, a: np.result_type(a, a),
    "iscomplexobj": lambda np, a: np.iscomplexobj(a),
    "apply_along_axis": lambda np, a: np.apply_along_axis(lambda x: x[:2], 1, a),
    "vectorize": lambda np, a: np.vectorize(lambda x: 1)(a),
    "add.reduce": lambda np, a: np.add.reduce(a),
    "maximum.accumulate": lambda np, a: np.maximum.accumulate(a),
    "add.reduceat": lambda np, a: np.add.reduceat(a, [0, 1]),
    "equal.outer": lambda np, a: np.equal.outer(a[0], a[1]),
}

# In-place calls: the array afterwards is the result.
INPLACE = {
    "set element": lambda np, a: a.__setitem__((0, 1), a[1, 0]),
    "set row": lambda np, a: a.__setitem__(0, a[1]),
    "set all": lambda np, a: a.__setitem__(..., a[1, 1]),
    "set overlap": lambda np, a: a.__setitem__((slice(None), slice(1, None)), a[:, :-1]),
    "set mask": lambda np, a: a.__setitem__(np.array([[True, False, True], [False, False, True]]), a[1, 1]),
    "set fancy": lambda np, a: a.__setitem__(([0, 1], [1, 1]), a[1, :2]),
    "set zero": lambda np, a: a.__setitem__(0, 0),
    "set string": lambda np, a: a.__setitem__(0, "1"),
    "set None": lambda np, a: a.__setitem__(0, None),
    "fill": lambda np, a: a.fill(a[1, 0]),
    "flat set": lambda np, a: a.flat.__setitem__(slice(1, 4), a[1, :2]),
    "put": lambda np, a: np.put(a, [0, 4, -1], a[1, :2]),
    "place": lambda np, a: np.place(a, np.array([[True, False, True], [True, False, True]]), a[1, :2]),
    "putmask": lambda np, a: np.putmask(a, np.array([[True, False, True], [True, False, True]]), a[1, :2]),
    "copyto": lambda np, a: np.copyto(a, a[1]),
    "copyto where": lambda np, a: np.copyto(a, a[1, 0], where=np.array([True, False, True])),
    "put_along_axis": lambda np, a: np.put_along_axis(a, np.array([[1], [2]]), a[1, 1], 1),
    "fill_diagonal": lambda np, a: np.fill_diagonal(a, a[1, 2]),
    "sort": lambda np, a: a.sort(),
    "iadd": lambda np, a: a.__iadd__(a[0]),
    "add.at": lambda np, a: np.add.at(a, [0, 0], a[1]),
}

# Moving elements about works for every dtype.
MOVES = {
    "copy", "copy F", "T", "reshape", "reshape F", "ravel", "flatten F", "row", "element", "slice", "fancy", "fancy pairs",
    "mask", "mask rows", "newaxis", "flat", "flat slice", "take", "take flat", "take_along_axis", "compress", "extract",
    "concatenate", "concatenate 1", "stack", "vstack", "hstack", "dstack", "column_stack", "append", "insert", "delete",
    "tile", "repeat", "roll", "roll flat", "flip", "rot90", "resize", "broadcast_to", "expand_dims", "split", "block",
    "diagonal", "zeros_like", "empty_like", "full_like", "meshgrid", "tolist", "item", "tobytes", "repr", "str",
    "where", "choose",
}
SETS = {"set element", "set row", "set all", "set overlap", "set mask", "set fancy", "fill", "flat set", "put", "place",
        "putmask", "copyto", "copyto where", "put_along_axis", "fill_diagonal"}
MUST_WORK = {name: MOVES | SETS for name in SAMPLES}
# Datetimes and timedeltas: casts, comparisons, arithmetic, reductions, sorting and searching.
TIMES = {"add int", "add ints", "all", "any", "apply_along_axis", "argmax", "argmin", "argsort", "argwhere", "array_equal",
         "array_equiv", "astype M8", "astype bool", "astype bytes", "astype float", "astype int", "astype m8", "astype str",
         "byteswap", "count_nonzero", "diag", "element repr", "element str", "equal", "equal.outer", "fmin", "isin",
         "isfinite", "isnan", "less", "less_equal", "max", "maximum", "min axis", "nonzero", "not_equal", "ones_like",
         "result_type", "searchsorted", "select", "set None", "set zero", "sort", "subtract", "unique", "unique all"}
for _name in ("M8", "M8us"):
    MUST_WORK[_name] |= TIMES | {"arange"}
for _name in ("m8", "m8nat"):
    MUST_WORK[_name] |= TIMES | {"absolute", "add", "add.reduce", "cumsum", "divide", "divide self", "divmod", "equal int",
                                 "floor_divide", "iadd", "mean", "multiply", "negative", "remainder", "set string",
                                 "sign", "sum", "sum axis"}
MUST_WORK["m8"] |= {"arange"}
# T1 strings: what str_ and bytes_ arrays do besides moving about.
STRINGS = {
    "diag", "ones_like", "element str", "element repr", "byteswap", "select", "nonzero", "count_nonzero", "argwhere",
    "astype bool", "sort", "argsort", "partition", "searchsorted", "lexsort", "unique", "unique all", "isin", "union1d",
    "intersect1d", "setdiff1d", "setxor1d", "array_equal", "array_equiv", "equal", "not_equal", "less", "less_equal",
    "add", "equal int", "any", "all", "argmax", "argmin", "min_scalar_type", "result_type", "iscomplexobj",
    "apply_along_axis", "vectorize", "equal.outer", "set zero", "set string", "iadd",
}
MUST_WORK["U"] |= STRINGS | {"astype str"}
MUST_WORK["S"] |= STRINGS | {"astype bytes"}
# Records and raw bytes compare and sort field by field; records take numbers in every field.
for _name in ("V", "record", "aligned"):
    MUST_WORK[_name] |= {"equal", "not_equal", "sort", "argsort", "searchsorted", "unique", "unique all", "isin",
                         "select", "diag", "apply_along_axis", "vectorize", "element repr", "element str"}
for _name in ("record", "aligned"):
    MUST_WORK[_name] |= {"set zero", "set string", "ones_like"}


def outcome(call, np, a, inplace):
    """``(result, None)`` or ``(None, error)``; a Rust panic is no error but a bug."""
    try:
        r = call(np, a)
    except Exception as e:
        assert type(e).__name__ != "PanicException", e
        return None, e
    return (a if inplace else r), None


def sweep(name, calls, inplace=False):
    """The calls whose result is wrong, and those of ``MUST_WORK`` that raise."""
    wrong = []
    for what, call in calls.items():
        theirs = SAMPLES[name].copy()
        ours = numers.array(theirs)
        want, refused = outcome(call, numpy, theirs, inplace)
        got, error = outcome(call, numers, ours, inplace)
        if error is not None:
            if what in MUST_WORK[name] and refused is None:
                wrong.append(f"{what}: {type(error).__name__}: {error}")
            # A failed call must leave the array as it was.
            elif not same(ours, SAMPLES[name]):
                wrong.append(f"{what}: failed half way: {ours!r}")
        elif refused is not None:
            wrong.append(f"{what}: gives {got!r}, NumPy raises {type(refused).__name__}: {refused}")
        elif not same(got, want):
            wrong.append(f"{what}: gives {got!r}, NumPy {want!r}")
    return wrong


@pytest.mark.filterwarnings("ignore")
@params
def test_sweep(name):
    wrong = sweep(name, CALLS) + sweep(name, INPLACE, True)
    assert not wrong, "\n" + "\n".join(wrong)


# The same dtypes next to a numeric array ``x`` of the shape of ``a``: as ``dtype=`` (``d``), in ``out=`` and as the
# other operand.
def _with_out(call, *shapes):
    def run(np, x, a, d):
        outs = [np.zeros(s, d) for s in shapes]
        call(np, x, outs[0] if len(outs) == 1 else tuple(outs))
        return outs
    return run


BINARY = ["add", "subtract", "multiply", "divide", "floor_divide", "remainder", "fmod", "power", "float_power", "maximum",
          "minimum", "fmax", "fmin", "equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "logical_and",
          "logical_or", "logical_xor", "arctan2", "hypot", "copysign", "nextafter", "logaddexp", "heaviside", "ldexp",
          "bitwise_and", "left_shift", "gcd", "divmod"]
BESIDE = {f"x {op} a": lambda np, x, a, d, op=op: getattr(np, op)(x, a) for op in BINARY}
BESIDE |= {f"a {op} x": lambda np, x, a, d, op=op: getattr(np, op)(a, x) for op in BINARY}
BESIDE |= {f"{op} dtype=": lambda np, x, a, d, op=op: getattr(np, op)(x, x, dtype=d) for op in BINARY}
BESIDE |= {f"{m} dtype=": lambda np, x, a, d, m=m: getattr(np, m)(x, dtype=d)
           for m in ("sum", "prod", "cumsum", "cumprod", "mean", "var", "std", "nansum", "nanprod", "nanmean", "nanvar",
                     "nancumsum", "nancumprod", "sqrt", "modf", "frexp", "negative", "trace", "cov", "corrcoef")}
BESIDE |= {f"{m} out=": _with_out(lambda np, x, out, m=m: getattr(np, m)(x, out=out), ())
           for m in ("sum", "prod", "mean", "var", "max", "min", "any", "all", "argmax", "argmin", "median", "nansum",
                     "nanmax", "trace")}
BESIDE |= {f"{m} out=": _with_out(lambda np, x, out, m=m: getattr(np, m)(x, axis=1, out=out), (2, 3))
           for m in ("cumsum", "cumprod", "nancumsum")}
BESIDE |= {f"{m} out=": _with_out(lambda np, x, out, m=m: getattr(np, m)(x, out=out), (2, 3))
           for m in ("sqrt", "negative", "isnan", "conjugate", "round", "floor", "fix")}
BESIDE |= {
    "add out=": _with_out(lambda np, x, out: np.add(x, x, out=out), (2, 3)),
    "add out= unsafe": _with_out(lambda np, x, out: np.add(x, x, out=out, casting="unsafe"), (2, 3)),
    "add out= where=": _with_out(lambda np, x, out: np.add(x, x, out=out, where=x > 1), (2, 3)),
    "less out=": _with_out(lambda np, x, out: np.less(x, 2, out=out), (2, 3)),
    "divmod out=": _with_out(lambda np, x, out: np.divmod(x, 2, out=out), (2, 3), (2, 3)),
    "modf out=": _with_out(lambda np, x, out: np.modf(x, out=out), (2, 3), (2, 3)),
    "frexp out=": _with_out(lambda np, x, out: np.frexp(x, out=out), (2, 3), (2, 3)),
    "ldexp out=": _with_out(lambda np, x, out: np.ldexp(x, 2, out=out), (2, 3)),
    "clip out=": _with_out(lambda np, x, out: np.clip(x, 1, 2, out=out), (2, 3)),
    "matmul out=": _with_out(lambda np, x, out: np.matmul(x, x.T, out=out), (2, 2)),
    "dot out=": _with_out(lambda np, x, out: np.dot(x, x.T, out=out), (2, 2)),
    "einsum out=": _with_out(lambda np, x, out: np.einsum("ij,ij->i", x, x, out=out), (2,)),
    "take out=": _with_out(lambda np, x, out: np.take(x, [0, 1], axis=1, out=out), (2, 2)),
    "compress out=": _with_out(lambda np, x, out: np.compress([True, False, True], x, axis=1, out=out), (2, 2)),
    "choose out=": _with_out(lambda np, x, out: np.choose([0, 1, 0], [x[0], x[1]], out=out), (3,)),
    "concatenate out=": _with_out(lambda np, x, out: np.concatenate([x, x], out=out), (4, 3)),
    "concatenate out= unsafe": _with_out(lambda np, x, out: np.concatenate([x, x], out=out, casting="unsafe"), (4, 3)),
    "quantile out=": _with_out(lambda np, x, out: np.quantile(x, 0.5, out=out), ()),
    "add.reduce out=": _with_out(lambda np, x, out: np.add.reduce(x, out=out), (3,)),
    "less.reduce out=": _with_out(lambda np, x, out: np.logical_and.reduce(x, out=out), (3,)),
    "add.accumulate out=": _with_out(lambda np, x, out: np.add.accumulate(x, out=out), (2, 3)),
    "add.reduceat out=": _with_out(lambda np, x, out: np.add.reduceat(x, [0, 1], out=out), (2, 3)),
    "add.outer out=": _with_out(lambda np, x, out: np.add.outer(x[0], x[1], out=out), (3, 3)),
    "add.reduce dtype=": lambda np, x, a, d: np.add.reduce(x, dtype=d),
    "add.accumulate dtype=": lambda np, x, a, d: np.add.accumulate(x, dtype=d),
    "add.reduceat dtype=": lambda np, x, a, d: np.add.reduceat(x, [0, 1], dtype=d),
    "subtract.reduce dtype=": lambda np, x, a, d: np.subtract.reduce(x, dtype=d),
    "matmul dtype=": lambda np, x, a, d: np.matmul(x, x.T, dtype=d),
    "vecdot dtype=": lambda np, x, a, d: np.vecdot(x, x, dtype=d),
    "einsum dtype=": lambda np, x, a, d: np.einsum("ij,ij->i", x, x, dtype=d),
    "concatenate dtype=": lambda np, x, a, d: np.concatenate([x, x], dtype=d, casting="unsafe"),
    "cumulative_sum dtype=": lambda np, x, a, d: np.cumulative_sum(x, axis=1, dtype=d),
    "cumulative_prod dtype=": lambda np, x, a, d: np.cumulative_prod(x, axis=1, dtype=d),
    "arange dtype=": lambda np, x, a, d: np.arange(0, 3, dtype=d),
    "linspace dtype=": lambda np, x, a, d: np.linspace(0, 1, 3, dtype=d),
    "linspace arrays dtype=": lambda np, x, a, d: np.linspace(x[0], x[1], 3, dtype=d),
    "logspace dtype=": lambda np, x, a, d: np.logspace(0, 1, 3, dtype=d),
    "geomspace dtype=": lambda np, x, a, d: np.geomspace(1, 2, 3, dtype=d),
    "eye dtype=": lambda np, x, a, d: np.eye(2, dtype=d),
    "identity dtype=": lambda np, x, a, d: np.identity(2, dtype=d),
    "tri dtype=": lambda np, x, a, d: np.tri(2, dtype=d),
    "indices dtype=": lambda np, x, a, d: np.indices((2, 2), dtype=d),
    "ones dtype=": lambda np, x, a, d: np.ones(2, dtype=d),
    "full_like dtype=": lambda np, x, a, d: np.full_like(x, 1, dtype=d),
    "ones_like dtype=": lambda np, x, a, d: np.ones_like(x, dtype=d),
    "astype": lambda np, x, a, d: x.astype(d),
    "asarray": lambda np, x, a, d: np.asarray(x, d),
    "view": lambda np, x, a, d: x.view(d),
    "fromiter": lambda np, x, a, d: np.fromiter([1, 2], d),
    "where": lambda np, x, a, d: np.where(x > 1, x, a),
    "where condition": lambda np, x, a, d: np.where(a, x, 0),
    "where=": lambda np, x, a, d: np.sum(x, where=a),
    "add where=": lambda np, x, a, d: np.add(x, x, where=a, out=np.zeros((2, 3))),
    "initial=": lambda np, x, a, d: np.sum(x, initial=a[0, 0]),
    "max initial=": lambda np, x, a, d: np.max(x, initial=a[0, 0]),
    "clip low": lambda np, x, a, d: np.clip(x, a, 3),
    "clip high": lambda np, x, a, d: np.clip(x, None, a),
    "clip scalar": lambda np, x, a, d: np.clip(x, a[0, 0], None),
    "set": lambda np, x, a, d: x.__setitem__(..., a) or x,
    "set element": lambda np, x, a, d: x.__setitem__((0, 0), a[0, 0]) or x,
    "set mask": lambda np, x, a, d: x.__setitem__(x > 1, a[0, 0]) or x,
    "copyto": lambda np, x, a, d: np.copyto(x, a) or x,
    "copyto unsafe": lambda np, x, a, d: np.copyto(x, a, casting="unsafe") or x,
    "put": lambda np, x, a, d: np.put(x, [0, 1], a[0, :2]) or x,
    "putmask": lambda np, x, a, d: np.putmask(x, x > 1, a) or x,
    "fill_diagonal": lambda np, x, a, d: np.fill_diagonal(x, a[0, 0]) or x,
    "add.at": lambda np, x, a, d: np.add.at(x, [0, 0], a) or x,
    "a index": lambda np, x, a, d: x[a],
    "take a": lambda np, x, a, d: np.take(x, a),
    "repeat a": lambda np, x, a, d: np.repeat(x[0], a[0]),
    "concatenate": lambda np, x, a, d: np.concatenate([x, a]),
    "append": lambda np, x, a, d: np.append(x, a),
    "insert": lambda np, x, a, d: np.insert(x, 0, a[0], axis=0),
    "select": lambda np, x, a, d: np.select([x > 1], [x], a),
    "choose": lambda np, x, a, d: np.choose([0, 1, 0], [x[0], a[0]]),
    "searchsorted": lambda np, x, a, d: np.searchsorted(x[0], a[0]),
    "digitize": lambda np, x, a, d: np.digitize(x[0], a[0]),
    "isin": lambda np, x, a, d: np.isin(x, a),
    "union1d": lambda np, x, a, d: np.union1d(x, a),
    "setdiff1d": lambda np, x, a, d: np.setdiff1d(x, a),
    "lexsort": lambda np, x, a, d: np.lexsort((x[0], a[0])),
    "array_equal": lambda np, x, a, d: np.array_equal(x, a),
    "isclose": lambda np, x, a, d: np.isclose(x, a),
    "isclose tolerance": lambda np, x, a, d: np.isclose(x, x, atol=a[0, 0]),
    "dot": lambda np, x, a, d: np.dot(x, a.T),
    "matmul": lambda np, x, a, d: x @ a.T,
    "einsum": lambda np, x, a, d: np.einsum("ij,ij->i", x, a),
    "tensordot": lambda np, x, a, d: np.tensordot(x, a),
    "kron": lambda np, x, a, d: np.kron(x, a),
    "cross": lambda np, x, a, d: np.cross(x, a),
    "outer": lambda np, x, a, d: np.outer(x, a),
    "add.outer": lambda np, x, a, d: np.add.outer(x[0], a[0]),
    "convolve": lambda np, x, a, d: np.convolve(x[0], a[0]),
    "correlate": lambda np, x, a, d: np.correlate(x[0], a[0]),
    "interp": lambda np, x, a, d: np.interp(x[0], [0, 1, 2], a[0]),
    "interp x": lambda np, x, a, d: np.interp(a[0], [0, 1, 2], x[0]),
    "average weights": lambda np, x, a, d: np.average(x, weights=a),
    "bincount weights": lambda np, x, a, d: np.bincount([0, 1, 1], weights=a[0]),
    "histogram bins": lambda np, x, a, d: np.histogram(x, bins=a[0]),
    "histogram weights": lambda np, x, a, d: np.histogram(x, weights=a),
    "cov y": lambda np, x, a, d: np.cov(x, a),
    "quantile q": lambda np, x, a, d: np.quantile(x, a[0, 0]),
    "solve": lambda np, x, a, d: np.linalg.solve(np.eye(2), a),
    "lstsq": lambda np, x, a, d: np.linalg.lstsq(x, a)[0],
    "polyval": lambda np, x, a, d: np.polyval([1, 2], a),
    "pad values": lambda np, x, a, d: np.pad(x, 1, constant_values=a[0, 0]),
    "gradient spacing": lambda np, x, a, d: np.gradient(x[0], a[0]),
    "trapezoid x": lambda np, x, a, d: np.trapezoid(x[0], a[0]),
    "diff prepend": lambda np, x, a, d: np.diff(x[0], prepend=a[0]),
    "linspace ends": lambda np, x, a, d: np.linspace(x, a, 3),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", ["i8", "f8", "c16", "?"])
@params
def test_sweep_beside_numbers(name, kind):
    wrong, d = [], SAMPLES[name].dtype
    for what, call in BESIDE.items():
        x = numpy.array([[0, 1, 2], [3, 1, 2]]).astype(kind)
        want, refused = outcome(lambda np, x: call(np, x, SAMPLES[name].copy(), d), numpy, x.copy(), False)
        ours = numers.array(SAMPLES[name]), numers.dtype(d)
        got, error = outcome(lambda np, x: call(np, x, *ours), numers, numers.array(x), False)
        if error is None and refused is not None:
            wrong.append(f"{what}: gives {got!r}, NumPy raises {type(refused).__name__}: {refused}")
        elif error is None and not same(got, want):
            wrong.append(f"{what}: gives {got!r}, NumPy {want!r}")
        elif isinstance(error, NotImplementedError):
            names = {w for w in re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)+", str(error)) if not hasattr(numers, w)}
            if names:
                wrong.append(f"{what}: names {names} in {error}")
    assert not wrong, "\n" + "\n".join(wrong)


@params
def test_exchange_both_ways(name):
    theirs = SAMPLES[name]
    for view in (theirs, theirs.T, theirs[:, ::-1], theirs[1, 1:], theirs[:, :0], theirs[0, 0:1].reshape(())):
        ours = numers.asarray(view)
        assert (ours.shape, ours.dtype) == (view.shape, view.dtype)
        back = numpy.asarray(ours)
        # By values: NumPy leaves the padding of records it copies uninitialized.
        assert back.dtype == view.dtype and str(back.tolist()) == str(view.tolist())
    ours = numers.asarray(theirs)
    assert numpy.shares_memory(numpy.asarray(ours), theirs)
    other = numers.array(theirs)
    numpy.asarray(other)[...] = theirs[1, 0]
    assert same(other, numpy.full_like(theirs, theirs[1, 0]))


@params
def test_pickle_and_copy(name):
    a = numers.array(SAMPLES[name])
    for b in (pickle.loads(pickle.dumps(a)), copy.deepcopy(a)):
        assert same(b, SAMPLES[name]) and b.dtype == a.dtype
    d = a.dtype
    assert pickle.loads(pickle.dumps(d)) == d and repr(pickle.loads(pickle.dumps(d))) == repr(d)
    for x in a.ravel():
        y = pickle.loads(pickle.dumps(x))
        assert type(x) is type(y) and str(x) == str(y)


@params
def test_iteration_and_elements(name):
    theirs = SAMPLES[name]
    ours = numers.array(theirs)
    for row, want in zip(ours, theirs, strict=True):
        assert same(row, want)
    for x, want in zip(ours.flat, theirs.flat, strict=True):
        assert type(x).__name__ == type(want).__name__
        assert same(numers.array(x), numpy.array(want)) and x.dtype == want.dtype
        if name != "S":  # NumPy takes no subclass of `bytes`, not even its own users' (it calls `int`)
            assert same(numers.asarray(numpy.array(x)), numpy.array(want))


def test_a_record_is_a_view():
    a = numers.array(SAMPLES["record"])
    r = a[0, 0]
    a[0, 0] = (7, 8, "zz")
    assert r.item() == (7, 8.0, "zz") and len(r) == 3


@pytest.mark.parametrize("spec", [
    "U5", "S3", "V10", "U", "S", "V", "M8", "M8[ns]", "m8[25s]", "str", "bytes", "void", "datetime64[D]", "i4,f8",
    "i4,(2,3)f8,S3", "i4,", str, bytes, numpy.str_, numpy.bytes_, numpy.void, numpy.datetime64, numpy.timedelta64, RECORD, [],
    [("a", "i4", 3), ("b", "f8", (1, 2))], [(("T", "a"), "i4"), ("", "U2")], [("a", RECORD), ("b", "M8[s]")],
    {"names": ["a", "b"], "formats": ["i4", "f8"]}, {"names": ["a", "b"], "formats": ["i4", "f8"], "offsets": [8, 0]},
    {"names": ["a", "b"], "formats": ["i4", "f8"], "offsets": [0, 8], "itemsize": 20}, {"a": ("i4", 4), "b": ("i4", 0)},
    {"names": ["a", "b"], "formats": ["i4", "f8"], "titles": ["A", None], "aligned": True}, (str, 7), (numpy.void, 10),
    ALIGNED, numpy.dtype("U5"), numpy.dtype("M8[ns]"), numpy.dtype((numpy.record, RECORD)),
], ids=str)
@pytest.mark.parametrize("align", [False, True])
def test_dtypes(spec, align):
    try:
        want = numpy.dtype(spec, align=align)
    except ValueError:  # the size is no multiple of the alignment
        with pytest.raises(ValueError):
            numers.dtype(spec, align=align)
        return
    got = numers.dtype(spec, align=align)
    for attr in ("name", "str", "kind", "char", "num", "itemsize", "alignment", "byteorder", "names", "isalignedstruct",
                 "isnative", "hasobject", "isbuiltin", "ndim", "shape"):
        if attr == "name" and want.type is numpy.record:  # numers has no record type
            continue
        if attr == "isbuiltin" and want.kind in "Mm":  # 1 for the class datetime64 and 0 for "M8", which are equal
            continue
        assert getattr(got, attr) == getattr(want, attr), attr
    assert got.flags == want.flags & 0xFF  # above are internal bits that depend on how the dtype was written
    if want.type is not numpy.record:
        assert repr(got) == repr(want) and str(got) == str(want)
    assert got == want and numpy.dtype(got) == want and numers.dtype(want) == got and len(got) == len(want)
    assert hash(got) == hash(numers.dtype(want))
    again = pickle.loads(pickle.dumps(got))
    assert again == got and again.isalignedstruct == got.isalignedstruct
    try:
        descr = want.descr
    except ValueError:
        with pytest.raises(ValueError):
            got.descr
    else:
        assert got.descr == descr
    if want.names:
        assert {k: (v[0], *v[1:]) for k, v in want.fields.items()} == dict(got.fields)
        for key in (want.names[0], 0, -1, list(want.names[:1])):
            assert got[key] == want[key] and str(got[key]) == str(want[key])


@pytest.mark.parametrize("spec, error", [
    ("a5", TypeError), ("U-1", TypeError), ("M8[xx]", TypeError), ("M8[s/3]", ValueError), ("i4,xx", TypeError),
    ([("a", "i4"), ("a", "f8")], ValueError), ([("a",)], TypeError), ([(5, "i4")], TypeError), (["i4"], TypeError),
    ({"names": ["a"], "formats": ["i4"], "itemsize": 2}, ValueError), (">U5", NotImplementedError),
    ("3i4", NotImplementedError), (("f8", (2, 3)), NotImplementedError), ([("a", ">i4")], NotImplementedError),
    ([("a", "O")], TypeError), ("O", TypeError), ({"names": ["a"], "formats": {"i4"}}, TypeError),
    ({"names": {"a"}, "formats": ["i4"]}, TypeError),  # sets have no order
], ids=str)
def test_dtype_errors(spec, error):
    with pytest.raises(error):
        numers.dtype(spec)


DATES = [dt.datetime(2020, 1, 2, 3, 4, 5, 6), dt.date(1969, 12, 31)]


@pytest.mark.parametrize("value, dtype", [
    (["a", "bcd"], None), ([b"a", b"bcd"], None), ([["a", "b"], ["c", "d"]], None), ([""], None), ("abc", None), (b"ab\0", None),
    (["a", b"bcd"], None), (["a", 1], None), (["a", 1.5, True], None), ([b"a", 1], None), ([1, 2.5], "U"), ([1.5, 22], "U"),
    ([1, 200], "U2"), (["abc"], "U2"), (["abc"], "S"), ([b"abc"], "U"), ([], "U"), ([], "M8[s]"), ([1 + 2j, 1e20], "U"),
    (["\xe9\U0001f600"], None), (["12", "3"], int), (["1.5"], "f8"), (DATES, "M8"), (DATES, "M8[s]"), (DATES[:1], "M8[h]"),
    ([dt.timedelta(1, 2, 3)], "m8"), ([dt.timedelta(-1)], "m8[h]"), (["2020", "2020-02"], "M8"), (["2020", "NaT", ""], "M8[D]"),
    ([None, "2020"], "M8[s]"), ([5, -5], "M8[s]"), ([5, None], "m8[s]"), ([True], "m8[s]"), ([5], "m8"), (["5"], "m8[s]"),
    ([(1, 2.5), (3, 4)], "i4,f8"), ((1, 2.5), "i4,f8"), ([1, 2], "i4,f8"), ([[1, 2]], "i4,f8"), ([(1, "abc")], "i4,U2"),
    ([(1, (2, "x"))], [("a", "i4"), ("b", [("c", "i1"), ("d", "U2")])]), ([(1, [2, 3])], [("a", "i4"), ("b", "f8", 2)]),
    ([(1, 2)], [("a", "i4"), ("b", "f8", 2)]), ([("1", 2)], "i4,U2"), ([(1.5, b"x")], "i4,S2"), ([[(1, 2), (3, 4)]], "i4,i4"),
    ([b"abcd", b"a"], "V4"), ([b"abcd", b"a\0\0\0"], "V"), (b"ab", "V"), ([b"ab\0", b"c"], "S"), (["ab\0"], None), ([("2020", 3)], "M8[D],m8[s]"),
], ids=repr)
def test_creation(value, dtype):
    want, got = numpy.array(value, dtype), numers.array(value, dtype)
    assert same(got, want), (got, want)
    assert repr(got) == repr(want)


def test_creation_from_scalars_and_arrays():
    for np_scalars in (
        [numpy.datetime64("2020"), numpy.datetime64("2020-01-02")], [numpy.datetime64("NaT"), numpy.datetime64("2020", "s")],
        [numpy.timedelta64(1, "s"), 1], [numpy.timedelta64(1, "D"), numpy.timedelta64(1, "h")], [numpy.str_("ab"), "c"],
        [numpy.bytes_(b"ab")], [numpy.void(b"abc")], [SAMPLES["record"][0, 0], SAMPLES["record"][1, 1]],
        [SAMPLES["U"][0], SAMPLES["U"][1]], [SAMPLES["M8"][0], SAMPLES["M8us"][0]],
    ):
        want = numpy.array(np_scalars)
        assert same(numers.array(np_scalars), want)
        ours = [numers.array(x)[()] if isinstance(x, numpy.generic) else numers.array(x) if isinstance(x, numpy.ndarray) else x
                for x in np_scalars]
        assert same(numers.array(ours), want)


@pytest.mark.parametrize("value, dtype, error", [
    ([dt.datetime(2020, 1, 1)], None, TypeError), ([numpy.datetime64("2020"), 1], None, TypeError),
    ([5], "M8", ValueError), ([5.5], "M8[s]", ValueError), ([5.5], "m8[s]", ValueError), (["x"], "M8[s]", ValueError),
    (["2020-13"], "M8", ValueError), (["\xe9"], "S", ValueError), ([b"\xff"], "U", ValueError), (["x"], int, ValueError),
    ([(1, 2, 3)], "i4,f8", ValueError), ([1], "V4", TypeError), (["ab"], "V4", TypeError), ([b"abcdef", b"a"], "V", TypeError), ([None], "U3", TypeError),
    ([dt.datetime(2020, 1, 1, tzinfo=dt.UTC)], "M8[s]", NotImplementedError), (["2020-01-01T00+01"], "M8[h]", NotImplementedError),
], ids=repr)
def test_creation_errors(value, dtype, error):
    with pytest.raises(error):
        numers.array(value, dtype)


@pytest.mark.parametrize("dtype", ["U3", "U", "S3", "S", "V3", "M8[s]", "m8[s]", RECORD, ALIGNED, []], ids=str)
def test_filled(dtype):
    for make in (lambda np: np.zeros((2, 2), dtype), lambda np: np.zeros((), dtype), lambda np: np.zeros((2, 0), dtype)):
        want, got = make(numpy), make(numers)
        assert same(got, want) and repr(got) == repr(want)
    if dtype not in ("V3", []):
        assert same(numers.ones(2, dtype), numpy.ones(2, dtype))
        assert same(numers.full((2, 2), 5, dtype), numpy.full((2, 2), 5, dtype))


def test_mixed_joins():
    u, s = numpy.array(["a", "bcd"]), numpy.array([b"xyzzy"])
    for parts in ([u, u[:1].astype("U7")], [u, s], [SAMPLES["M8"][0], SAMPLES["M8us"][0]], [SAMPLES["m8"], SAMPLES["m8nat"]]):
        want = numpy.concatenate(parts)
        assert same(numers.concatenate([numers.array(p) for p in parts]), want)
    for parts in ([SAMPLES["U"], SAMPLES["M8"]], [SAMPLES["V"], SAMPLES["S"]], [SAMPLES["M8"], numpy.ones((2, 3))]):
        with pytest.raises(numpy.exceptions.DTypePromotionError):
            numpy.concatenate(parts)
        with pytest.raises((numers.exceptions.DTypePromotionError, NotImplementedError)):
            numers.concatenate([numers.array(p) for p in parts])


def test_fields_inside_larger_records():
    # Strides that are no multiple of the item size, and unaligned fields.
    rec = numpy.zeros(4, [("pad", "i1"), ("u", "U3"), ("c", "c16"), ("m", "M8[s]"), ("s", "S5")])
    rec["u"], rec["c"], rec["m"], rec["s"] = ["a", "bcd", "", "x"], [1, 2j, 3, 4], [1, 2, 3, 4], [b"a", b"bb", b"ccccc", b""]
    al = numpy.zeros(4, numpy.dtype([("f", "f8"), ("c", "c16"), ("u", "U3"), ("m", "M8[s]")], align=True))
    al["c"], al["u"], al["m"] = rec["c"], rec["u"], rec["m"]
    for base in (rec, al):
        for name in base.dtype.names:
            want = base[name]
            got = numers.asarray(want)
            assert same(got.copy(), want.copy())
            assert same(got[::-1].copy(), want[::-1].copy()) and same(got[[3, 1]], want[[3, 1]])
            assert same(numers.tile(got, 2), numpy.tile(want, 2)) and same(numers.roll(got, 1), numpy.roll(want, 1))
    assert same(numers.asarray(al["c"]) + 1, al["c"] + 1)


def test_frombuffer():
    raw = bytes(range(1, 49))
    for d in ("S2", "S5", "M8[s]", "m8[D]", "V3", "i4,f8", ALIGNED):
        n = len(raw) // numpy.dtype(d).itemsize
        assert same(numers.frombuffer(raw, d, n), numpy.frombuffer(raw, d, n))
    with pytest.raises(ValueError):
        numers.frombuffer(raw, "V")


def test_views_of_other_dtypes():
    a = numpy.array(["abc", "de"])
    for d in ("U1", "i4", "V12", "S4", "u1"):
        assert same(numers.array(a).view(d), a.view(d))
    m = SAMPLES["M8"]
    assert same(numers.array(m).view("i8"), m.view("i8")) and same(numers.array(m.view("i8")).view("M8[D]"), m)


def test_scalar_types():
    t = numers.datetime64("2020-01-02")
    assert t == numers.datetime64("2020-01-02T00") and hash(t) == hash(numers.datetime64("2020-01-02T00"))
    assert t != numers.datetime64("NaT") and numers.datetime64("NaT") != numers.datetime64("NaT")
    assert t == numpy.datetime64("2020-01-02") and t.item() == dt.date(2020, 1, 2) and t != 18263
    assert numers.timedelta64(1, "D") == numers.timedelta64(24, "h") and numers.timedelta64(dt.timedelta(1)).item() == dt.timedelta(1)
    s = numers.str_("abc")
    assert isinstance(s, str) and s == "abc" and hash(s) == hash("abc") and s.dtype == "U3" and type(s.item()) is str
    b = numers.bytes_(b"ab")
    assert isinstance(b, bytes) and b == b"ab" and b.dtype == "S2" and type(b.item()) is bytes
    v = numers.void(b"abc")
    assert v == numers.void(b"abc") and v.item() == b"abc" and numers.void(3).item() == b"\0\0\0"
    assert numers.void((1, 2.5), "i4,f8").item() == (1, 2.5)
    for ours, theirs in [("datetime64", ("2020", "s")), ("datetime64", ("2020", ("s", 25))), ("datetime64", ("NaT",)),
                         ("datetime64", ("NaT", "D")), ("datetime64", ()), ("timedelta64", (5, "D")), ("timedelta64", (5,)),
                         ("timedelta64", ("NaT", "s")), ("timedelta64", ("NaT",)), ("timedelta64", (5, "25s")), ("timedelta64", ())]:
        x, y = getattr(numers, ours)(*theirs), getattr(numpy, ours)(*theirs)
        assert repr(x) == repr(y).replace("np.", "numers.") and str(x) == str(y) and x.dtype == y.dtype, theirs
        assert x.item() == y.item() and bool(x) == bool(y)
    with pytest.raises(ValueError):
        numers.datetime64(5)
    for name in ("str_", "bytes_", "void", "datetime64", "timedelta64", "float32"):
        for kind in ("generic", "flexible", "character", "number", "integer", "signedinteger", "str_"):
            assert numers.issubdtype(getattr(numers, name), getattr(numers, kind)) == \
                numpy.issubdtype(getattr(numpy, name), getattr(numpy, kind)), (name, kind)


def test_integers_at_the_limits_of_int64():
    for v in (2**63 - 1, -(2**63)):  # the least one is NaT
        assert same(numers.array([v], "m8[s]"), numpy.array([v], "m8[s]"))
        assert same(numers.array([v], "M8[s]"), numpy.array([v], "M8[s]"))
        assert str(numers.timedelta64(v, "s")) == str(numpy.timedelta64(v, "s"))
    a = numers.array([1, 2], "m8[s]")
    for v in (2**63, 2**64, -(2**63) - 1):
        for call in (lambda: numers.array([v], "m8[s]"), lambda: numers.array([v], "M8[s]"), lambda: a.fill(v), lambda: a + v,
                     lambda: numers.where([True, False], a, v), lambda: numers.result_type(a, v)):
            with pytest.raises(OverflowError):
                call()


def test_times_are_not_taken_for_numbers():
    t = numers.timedelta64(5, "s")
    for call in (lambda: numers.linspace(t, 1.0, 3), lambda: numers.linspace(0, t, 3, dtype=complex),
                 lambda: numers.interp([0.5], [0, 1], [1j, 2j], left=t), lambda: numers.ones(2).sum(initial=t),
                 lambda: numers.ones(2, complex).sum(initial=t), lambda: numers.polynomial.polynomial.polyint([1.0], k=t),
                 lambda: numers.arange(0, t, dtype="f8"), lambda: numers.pad(numers.ones(2), 1, constant_values=t)):
        with pytest.raises((TypeError, NotImplementedError)):
            call()


@params
def test_files(name):
    a, b = numers.array(SAMPLES[name]), io.BytesIO()
    calls = (lambda: numers.savetxt(b, a), lambda: numers.fromstring("1 2", a.dtype, sep=" "))
    if a.dtype.kind in "USMm":  # strings and times are read from text, and written with a `%s` format
        for read in ("loadtxt", "genfromtxt"):
            line = ["2020-01-02 2021-03-04" if a.dtype.kind == "M" else "1 2"]
            assert same(getattr(numers, read)(line, a.dtype), getattr(numpy, read)(line, SAMPLES[name].dtype))
        written = io.BytesIO()
        numpy.savetxt(written, SAMPLES[name], fmt="%s")
        numers.savetxt(b, a, fmt="%s")
        assert b.getvalue() == written.getvalue()
        b = io.BytesIO()
        calls = (lambda: numers.fromstring("1 2", a.dtype, sep=" "),)
        with pytest.raises(TypeError):
            numers.savetxt(b, a)
    elif a.dtype.names is None:  # records read text files
        calls += (lambda: numers.loadtxt(["1 2"], a.dtype), lambda: numers.genfromtxt(["1 2"], a.dtype))
    for call in calls:
        # Records with a str field are written, but not with a number format, as in NumPy.
        with pytest.raises((NotImplementedError, TypeError) if a.dtype.names else NotImplementedError):
            call()
    assert b.getvalue() == b""


def test_errors_say_whose_they_are():
    s = numers.array(["a"])
    with pytest.raises(TypeError, match="<U1"):
        s.max()
    with pytest.raises(TypeError):
        numers.linalg.svd(numers.array([["a"]]))
    with pytest.raises(BufferError):
        s.__dlpack__()
