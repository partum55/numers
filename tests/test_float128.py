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
    with pytest.raises(NotImplementedError, match="float128"):
        nr.sin(a)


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
