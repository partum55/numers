"""numers' own float128: binary128 on every machine, checked against exact fractions."""

import pickle
from fractions import Fraction

import numers as nr
import numpy as np
import pytest

F = nr.float128


def exact(x):
    return Fraction(str(x))


def test_dtype_and_names():
    d = nr.dtype("float128")
    assert (d.itemsize, d.kind, d.name, str(d)) == (16, "f", "float128", "float128")
    assert repr(d) == "dtype('float128')"
    assert d.type is F and nr.dtype(F) == d and nr.issubdtype(d, nr.floating)
    # longdouble stays float64: NumPy code that asks for it keeps every function.
    assert nr.longdouble is nr.float64 and nr.float128 is not nr.float64


def test_scalars_keep_every_digit():
    x = F("0.1")
    assert str(x) == "0.1" and repr(x) == "numers.float128('0.1')"
    assert x != 0.1 and float(x) == 0.1
    assert str(F(0.1)) == "0.1000000000000000055511151231257827"
    third = F(1) / F(3)
    assert abs(exact(third) - Fraction(1, 3)) < Fraction(1, 10**34)
    assert isinstance(third, F) and isinstance(third + 1, F) and isinstance(2.5 * third, F)
    assert F(1) + F("1e-30") > F(1)
    assert int(F("-12.75")) == -12 and bool(F("1e-4000")) and not F(0)
    assert format(third, ".20f") == "0.33333333333333333333"
    assert pickle.loads(pickle.dumps(third)) == third
    assert hash(F(2)) == hash(2.0)


def test_arrays():
    a = nr.array(["0.1", "0.2"], dtype=F)
    assert a.dtype == "float128"
    assert repr(a) == "array([0.1, 0.2], dtype=float128)"
    # 0.1 + 0.2 is not 0.3 in binary128 either.
    assert a.sum() == F("0.30000000000000000000000000000000004") and isinstance(a.sum(), F)
    assert nr.array([0.1, 0.2]).sum() != 0.3
    b = a * 10
    assert b.dtype == F and b.tolist() == [F(1), F(2)]
    assert (a < 0.15).tolist() == [True, False]
    assert nr.sqrt(a)[1] == nr.sqrt(F("0.2"))
    assert nr.array([F(1), 2.5]).dtype == F
    assert nr.array([F("0.1")])[0] == F("0.1")
    assert a.astype("float64").tolist() == [0.1, 0.2]
    assert nr.arange(4, dtype=F).reshape(2, 2).sum(axis=0).tolist() == [F(2), F(4)]
    assert nr.sort(nr.array([3, 1, 2], dtype=F)).tolist() == [F(1), F(2), F(3)]
    assert nr.concatenate([a, a]).shape == (4,)
    assert nr.full(2, 7, dtype=F).tolist() == [F(7), F(7)]
    assert nr.ones(2, dtype=F).mean() == 1
    assert nr.sin(a)[0] == nr.sin(F("0.1"))


def test_against_numpy_where_float64_is_exact():
    values = np.arange(-6, 6, dtype="float64").reshape(3, 4) / 4
    q = nr.asarray(values.tolist(), dtype=F)
    for name in ["add", "subtract", "multiply", "maximum", "minimum"]:
        got = getattr(nr, name)(q, q[::-1]).astype("float64")
        assert got.tolist() == getattr(np, name)(values, values[::-1]).tolist(), name
    for name in ["negative", "absolute", "floor", "ceil", "trunc", "rint", "square", "sign"]:
        assert getattr(nr, name)(q).astype("float64").tolist() == getattr(np, name)(values).tolist(), name
    for name in ["sum", "prod", "max", "min", "mean", "var", "std", "cumsum", "argmax", "any", "all"]:
        for axis in [None, 0, 1]:
            got = getattr(nr, name)(q, axis=axis).astype("float64").tolist()
            assert np.allclose(got, getattr(np, name)(values, axis=axis)), (name, axis)


def test_nothing_reads_the_bytes_as_numpys_long_double(tmp_path):
    a = nr.ones(2, dtype=F)
    with pytest.raises(AttributeError, match="float128"):
        a.__array_interface__
    with pytest.raises((ValueError, TypeError, BufferError)):
        memoryview(a)
    with pytest.raises((NotImplementedError, OSError), match="float128"):
        nr.save(tmp_path / "q.npy", a)
    for x in [a, a[0]]:
        with pytest.raises(TypeError, match="float128"):
            np.asarray(x)
    # And the other way: the 16 bytes of a long double are not a binary128.
    if np.longdouble(0).itemsize == 16:
        with pytest.raises(TypeError, match="long double"):
            nr.asarray(np.ones(2, dtype=np.longdouble))


def test_scalar_converts():
    x = F("2.5")
    assert nr.float64(x) == 2.5 and nr.array([x], dtype="float64").tolist() == [2.5]
    assert nr.array(F(2**62) + 1, dtype="int64").item() == 2**62 + 1
    assert round(x) == 2 and x.imag == 0 and x.real == x and x.item() is x


def test_finfo():
    info = nr.finfo(F)
    assert info.bits == 128 and info.precision == 33 and info.nmant == 112
    assert F(1) + info.eps > F(1) and F(1) + info.eps / 4 == F(1)
    assert info.max > F("1e4932")
    assert "float128" in repr(info)


SAME_AS_FLOAT64 = """
np.sort(T([3, np.nan, -1, 0.5, np.nan, 7]), descending=True)
np.argsort(T([3, np.nan, -1, 3, np.nan, 7]), descending=True, stable=True)
np.sort(T([[3, 1], [np.nan, 5]]), axis=0, descending=True)
[S(True), S(False)]
[S(x).as_integer_ratio() for x in (5, -0.875, 0, 2.0**70, 1e-300)]
[S(x).is_integer() for x in (5, 2.5, 0, np.nan, np.inf, 1e300)]
[S(2) + 2**64, S(2) - 2**70, 2**70 * S(2), S(2) / 2**70, S(2) // -2**64]
[2**70 > S(2), S(2) == 2**64, S(2**64) == 2**64]
T([1, 2]) + 2**70
np.logical_and.accumulate(T([1, 1, 0, 2]))
np.logical_or.reduceat(T([0, 1, 0, 0]), [0, 2])
np.sum(np.array([1, 2], "i4"), dtype=D)
np.prod(np.array([1.5, 2], "f4"), dtype=D)
np.mean(np.array([1.5, 2], "f4"), dtype=D)
np.std(np.array([1.5, 2], "f4"), dtype=D)
np.cumsum(np.array([1.5, 2], "f4"), dtype=D)
np.cumprod(np.array([1.5, 2], "f4"), dtype=D)
np.nansum(np.array([1.5, np.nan], "f4"), dtype=D)
np.nanprod(np.array([1.5, np.nan], "f4"), dtype=D)
np.nanmean(np.array([1.5, np.nan], "f4"), dtype=D)
np.nanstd(np.array([1.5, np.nan], "f4"), dtype=D)
np.nancumsum(np.array([1.5, np.nan], "f4"), dtype=D)
np.sum(np.array([1.5, 2], "f4"), out=T(0))
np.add.reduce(T([-0.0]), initial=S(-0.0))
np.add.reduce(T([1.0]), initial=S(3))
np.max(T([1.0]), initial=S(3))
np.sum(T([1.0]), initial=S(3))
np.sum(np.array([1.0], "f4"), initial=S(3))
[np.can_cast(D, x) for x in ("S", "U", "S4", "U99")]
T([1, 2]).astype("u1", casting="same_value")
np.array([1, 2], "u1").astype(D, casting="same_value")
np.divide(7, 2, dtype=D)
np.divide(np.array([7]), np.array([2]), signature=(D, D, D))
np.quantile(T([4, 1, 7, 2]), 0.4, weights=T([1, 1, 3, 1]), method="inverted_cdf")
np.quantile(T([4, np.nan]), [0.4, 1], weights=T([1, 1]), method="inverted_cdf")
np.nanmax(T([1, np.nan]), initial=S(3))
np.nanvar(T([1, np.nan, 3]), mean=S(2))
np.sort_complex(T([3, 1]))
[np.bartlett(S(5)), np.bartlett(S(1)), np.bartlett(S(0))]
[f(S(6)).astype("f4") for f in (np.blackman, np.hamming, np.hanning)]
np.kaiser(S(6), 14).astype("f4")
np.equal.accumulate(T([0, 1, 1, 0]), dtype="?")
np.true_divide(T([1, 2]), T([4, 5]), dtype="f4")
np.true_divide(T([1, 2]), T([4, 5]), dtype="c16")
np.array(["NaT"], "M8[D]").astype(D)
T([np.nan, np.inf, 1]).astype("M8[D]")
np.array(S(np.nan), "M8[D]")
[np.spacing(S(1)) == np.finfo(D).eps, np.nextafter(S(1), S(2)) - 1 == np.finfo(D).eps]
np.nextafter(S(0), S(1)) == np.finfo(D).smallest_subnormal
np.ma.array(T([1, 2]), mask=[0, 1]).fill_value
np.ma.array(T([1, 2]), mask=[0, 1]).min()
np.ma.maximum_fill_value(T([1]))
"""


def _plain(x):
    """``x`` with every float as float64, and the dtypes that it had."""
    if isinstance(x, (list, tuple)):
        return [_plain(y) for y in x]
    if not isinstance(x, (nr.Array, nr.generic)):
        return type(x), x
    dtype = "float" if x.dtype in (F, nr.float64) else x.dtype
    return dtype, repr(nr.asarray(x).astype("f8" if dtype == "float" else x.dtype).tolist())


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("call", SAME_AS_FLOAT64.strip().splitlines())
def test_as_float64(call):
    def run(scalar):
        space = {"np": nr, "D": scalar, "S": scalar, "T": lambda x: nr.array(x, scalar)}
        return _plain(eval(call, space))

    assert run(F) == run(nr.float64)


@pytest.mark.parametrize(("message", "call"), [
    ("overflow encountered in multiply", lambda: nr.finfo(F).max * nr.array([F(2)])),
    ("underflow encountered in multiply", lambda: nr.finfo(F).tiny * nr.array([nr.finfo(F).tiny])),
    ("overflow encountered in cast", lambda: nr.array([nr.finfo(F).max]).astype("f4")),
    ("overflow encountered in cast", lambda: nr.array([F("1e300")]).astype("c8")),
    ("overflow encountered in dot", lambda: nr.dot(nr.array([nr.finfo(F).max]), nr.array([F(2)]))),
    ("overflow encountered in reduce", lambda: nr.array([nr.finfo(F).max] * 2).sum()),
    ("divide by zero encountered in floor_divide",
     lambda: nr.floor_divide.at(nr.array([1], F), [0], 0)),
])
def test_what_is_reported(message, call):
    with nr.errstate(all="raise"), pytest.raises(FloatingPointError, match=message):
        call()


def test_what_is_refused():
    with pytest.raises(ValueError, match="could not cast 'same_value' longdouble to ubyte"):
        nr.array([1.5], F).astype("u1", casting="same_value")
    with pytest.raises(ValueError, match="reduction operation maximum which has no identity"):
        nr.max(nr.array([], F))
    with pytest.raises(TypeError, match="No loop matching"):
        nr.less.accumulate(nr.array([1, 2], F))
    with pytest.raises(TypeError, match="'remainder' not supported"):
        F(7) % (2 + 0j)
    with pytest.raises(TypeError, match="Cannot cast ufunc 'divide'"):
        nr.divide(nr.array([1j]), nr.array([1j]), dtype=F)
    with pytest.raises(OverflowError, match="cannot convert Infinity to integer ratio"):
        F("inf").as_integer_ratio()
    with pytest.warns(nr.exceptions.ComplexWarning):
        nr.array([1 + 1j]).astype(F)


def test_range_of_a_histogram():
    # Ends that float64 would round to 1.
    eps = nr.finfo(F).eps
    for ends in ([1 + eps, F(2)], [F(0), 1 - eps]):
        for dtype in ("f2", "f4", "f8"):
            count, edges = nr.histogram(nr.array([1.0], dtype), bins=1, range=nr.array(ends))
            assert count.tolist() == [0] and edges.dtype == F
            assert (nr.histogram_bin_edges(nr.array([1.0], dtype), 1, ends) == edges).all()


def test_text_file(tmp_path):
    a = nr.array(["0.1", "-2.5"], F)
    a.tofile(tmp_path / "x", sep=" ")
    assert (nr.fromfile(tmp_path / "x", F, sep=" ") == a).all()
