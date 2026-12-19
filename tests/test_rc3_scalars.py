"""Methods and attributes of scalars, compared with NumPy's."""

import copy
import inspect
import numbers
import re
import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

VALUES = [("float64", 2.55), ("float32", -1.5), ("float16", 0.25), ("int8", -3), ("int64", 15), ("uint8", 200),
          ("bool", True), ("complex64", 1 + 2j), ("complex128", 0.5 - 1.25j), ("float64", float("nan"))]
CALLS = ["x.round()", "x.round(1)", "x.astype('f4')", "x.astype(int)", "x.astype(bool)", "x.max()", "x.min()", "x.sum()", "x.prod()", "x.mean()", "x.std()", "x.var()", "x.any()", "x.all()", "x.argmax()", "x.argmin()", "x.argsort()", "x.cumsum()", "x.cumprod()", "x.reshape(1)", "x.reshape(1,1)", "x.reshape(())", "x.reshape(2)", "x.ravel()", "x.flatten()", "x.squeeze()", "x.transpose()", "x.T", "x.real", "x.imag", "x.conj()", "x.conjugate()", "x.copy()", "x.tolist()", "x.item()", "x.item(0)", "x.item(1)", "x.item(())", "x.tobytes()", "x.repeat(3)", "x.take(0)", "x.take([0,0])", "x.clip(0,1)", "x.nonzero()", "x.byteswap()", "x.searchsorted(1)", "x.swapaxes(0,1)", "x.diagonal()", "x.trace()", "x.sort()", "x.fill(0)", "x.setflags(write=True)", "x.strides", "x.base", "x.device", "x.to_device('cpu')", "x.shape", "x.ndim", "x.size", "x.itemsize", "x.nbytes", "x.flags.writeable", "x.flags.owndata", "x.flags.c_contiguous", "x[()]", "x[...]", "x[None]", "x[0]", "x[1:]", "x['a']", "iter(x)", "len(x)", "x.__copy__()", "bytes(x.data)", "memoryview(x).readonly", "memoryview(x).format", "list(x.flat)", "x.__array_priority__", "x.sum(axis=0)", "x.max(keepdims=True)", "x.is_integer()", "x.as_integer_ratio()", "x.bit_count()", "x.numerator", "x.denominator", "x.compress([True])", "x.put(0,1)", "x.resize(())", "x.view()", "x.mT", "x.sum(dtype='f8')", "x.mean().round(2)", "x.getfield_", "isinstance(x,numbers.Number)", "isinstance(x,numbers.Real)", "isinstance(x,numbers.Integral)", "isinstance(x,numbers.Complex)"]


def outcome(code, x):
    with warnings.catch_warnings(), np.errstate(all="ignore"), nr.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            r = eval(code, {"x": x, "numbers": numbers})
        except Exception as e:
            kind = next(c for c in type(e).__mro__ if c.__module__ == "builtins")
            return "raises", kind.__name__
    return type(r).__name__.replace("ndarray", "Array"), re.sub(r"\b(np|numers)\.", "", repr(r))


# numers rounds booleans to themselves, and casts of NaN to integers depend on the platform in NumPy.
DIFFERENT = {("bool", "x.round()"), ("bool", "x.round(1)"), ("float64", "x.astype(int)")}


@pytest.mark.parametrize("name, value", VALUES)
@pytest.mark.parametrize("code", CALLS)
def test_methods_are_numpys(code, name, value):
    if (name, code) in DIFFERENT and not (name == "float64" and value == value):
        return
    assert outcome(code, getattr(nr, name)(value)) == outcome(code, getattr(np, name)(value))


def test_names_are_numpys():
    left_out = {"__array_struct__", "__array_wrap__", "__setstate__", "__class_getitem__", "dump", "dumps", "getfield", "setfield"}
    for name in {name for name, _ in VALUES}:
        theirs = {n for n in dir(getattr(np, name)) if n not in left_out}
        assert theirs <= set(dir(getattr(nr, name))), name
    assert nr.float64.astype.__doc__ == nr.Array.astype.__doc__ and inspect.isfunction(nr.generic.sum)


@pytest.mark.parametrize("name, value", VALUES[:-1])
def test_numpy_reads_scalars(name, value):
    ours, theirs = getattr(nr, name)(value), getattr(np, name)(value)
    for got in (np.asarray(ours), np.array([ours, ours])[0], ours.__array__(), np.maximum(ours, theirs)):
        assert got.dtype == theirs.dtype and got == theirs
    with_interface = type("Other", (), {"__array_interface__": ours.__array_interface__})()
    assert np.asarray(with_interface) == theirs  # the memory outlives the scalar
    assert (np.ones(2, theirs.dtype) * ours).dtype == theirs.dtype
    assert type(nr.ones(2, name) * ours) is nr.Array and type(ours * ours) is type(ours)
    assert nr.asarray(ours).dtype == name and nr.array([ours, ours]).dtype == name
    assert copy.deepcopy(ours) == copy.copy(ours) == ours


def test_generic_aliases_and_hashes():
    assert nr.floating[int].__origin__ is nr.floating
    for name, value in VALUES[:-1]:
        x = getattr(nr, name)(value)
        assert hash(x) == hash(x.copy()) == hash(value)


@pytest.mark.parametrize("dtype", ["f2", "f4", "f8", "i4", "?", "F", "D"])
def test_reductions_of_0d_arrays_and_no_axes(dtype):
    for a in (np.array(3).astype(dtype), np.array([[1, 2], [3, 5]]).astype(dtype)):
        ours = nr.array(a)
        for code in ("a.var(axis=())", "a.std(axis=())", "a.sum(axis=(), initial=2)", "a.mean(axis=())", "a.max(axis=())",
                     "a.var()", "a.std()", "a.argsort(axis=-1)", "a.sum(axis=0)", "a.max(axis=-1)", "a.sum(axis=(), where=False)"):
            got, want = eval(code, {"a": ours}), eval(code, {"a": a})
            assert got.dtype == want.dtype.name and got.tolist() == want.tolist(), code
    assert nr.array([0.5, 3], "f2").clip(0, 1).tolist() == [0.5, 1] and nr.int64(1).choose([4, 5]) == 5
    with pytest.raises(nr.exceptions.AxisError):
        nr.array(2.5).sum(axis=1)


def test_version():
    from importlib import metadata
    assert nr.__version__ == metadata.version("numers") and re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?", nr.__version__)
