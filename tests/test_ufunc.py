"""Ufunc objects, errstate and print options (expected values checked against NumPy 2.x)."""

import warnings

import pytest

import numers as nr


def test_ufunc_objects():
    assert isinstance(nr.add, nr.ufunc) and repr(nr.add) == "<ufunc 'add'>"
    assert (nr.add.nin, nr.add.nout, nr.sin.nin, nr.add.__name__) == (2, 1, 1, "add")
    assert nr.abs is nr.absolute and nr.acos is nr.arccos and nr.pow is nr.power
    a = nr.arange(6).reshape(2, 3)
    assert nr.add(a, 1).tolist() == [[1, 2, 3], [4, 5, 6]]
    assert nr.sin(nr.array([0.0])).tolist() == [0.0]
    r = nr.subtract(5, 3)
    assert type(r) is nr.int64 and r == 2
    assert type(nr.add(1.0, 2)) is nr.float64
    with pytest.raises(TypeError, match="takes from 2 to 3 positional arguments"):
        nr.add(1)


def test_out_where_casting_dtype():
    a = nr.arange(6).reshape(2, 3)
    o = nr.zeros((2, 3))
    assert nr.multiply(a, 2, out=o) is o and o.tolist() == [[0, 2, 4], [6, 8, 10]]
    o2 = nr.zeros((2, 3))
    assert nr.multiply(a, 2, o2) is o2
    assert nr.multiply(a, 2, out=(o2,)) is o2
    o3 = nr.zeros((2, 3), dtype="int64")
    assert nr.add(a, 1, where=a > 2, out=o3).tolist() == [[0, 0, 0], [4, 5, 6]]
    assert nr.add(a, 1.5, dtype="float32").dtype == nr.float32
    with pytest.raises(TypeError, match="casting rule 'same_kind'"):
        nr.add(a, 1.5, out=nr.zeros((2, 3), dtype="int64"))
    assert nr.add(a, 1.5, out=nr.zeros((2, 3), dtype="int64"), casting="unsafe").tolist() == [[1, 2, 3], [4, 5, 6]]
    with pytest.raises(ValueError, match="casting must be one of"):
        nr.add(a, 1, casting="bogus")


def test_reduce_accumulate_outer_at():
    a = nr.arange(6).reshape(2, 3)
    assert nr.add.reduce(a).tolist() == [3, 5, 7]
    assert nr.add.reduce(a, axis=None) == 15
    assert nr.add.reduce(a, axis=1, keepdims=True).tolist() == [[3], [12]]
    assert nr.multiply.reduce([1, 2, 3], initial=10) == 60
    assert nr.maximum.reduce([3, 1, 7]) == 7 and nr.logical_or.reduce([False, True]) == True  # noqa: E712
    assert nr.add.reduce(a, axis=(0, 1)) == 15
    assert nr.subtract.reduce(a).tolist() == [-3, -3, -3]
    with pytest.raises(ValueError, match="not reorderable"):
        nr.subtract.reduce(a, axis=(0, 1))
    with pytest.raises(ValueError, match="binary"):
        nr.sin.reduce(a)
    assert nr.multiply.accumulate(nr.array([1, 2, 3, 4])).tolist() == [1, 2, 6, 24]
    assert nr.add.accumulate(a, axis=1).tolist() == [[0, 1, 3], [3, 7, 12]]
    assert nr.add.outer([1, 2], [10, 20, 30]).tolist() == [[11, 21, 31], [12, 22, 32]]
    b = nr.zeros(4, dtype="int64")
    nr.add.at(b, [0, 0, 2], 1)
    assert b.tolist() == [2, 0, 1, 0]
    c = nr.array([1.0, -2.0])
    nr.negative.at(c, [1])
    assert c.tolist() == [1.0, 2.0]


def test_two_output_and_special():
    m, e = nr.frexp(nr.array([1.5, 4.0]))
    assert m.tolist() == [0.75, 0.5] and e.tolist() == [1, 3] and e.dtype == nr.int32
    assert nr.modf(2.5) == (0.5, 2.0)
    assert nr.ldexp(1.5, 3) == 12.0
    q, r = nr.divmod(nr.array([7, -7]), 3)
    assert q.tolist() == [2, -3] and r.tolist() == [1, 2]
    assert nr.matmul(nr.ones((2, 2)), nr.ones(2)).tolist() == [2.0, 2.0]


def test_errstate():
    assert nr.geterr() == {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
    with nr.errstate(divide="ignore"):
        assert nr.geterr()["divide"] == "ignore"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert nr.divide(nr.array([1.0]), 0).tolist() == [float("inf")]
    assert nr.geterr()["divide"] == "warn"
    with pytest.raises(FloatingPointError, match="divide by zero encountered in divide"):
        with nr.errstate(all="raise"):
            nr.array([1.0]) / 0
    with pytest.warns(RuntimeWarning, match="invalid value encountered in sqrt"):
        nr.sqrt(nr.array([-1.0]))
    calls = []
    with nr.errstate(divide="call", call=lambda *args: calls.append(args)):
        nr.array([1.0]) / 0
    assert calls == [("divide by zero", 1)] and nr.geterrcall() is None
    old = nr.seterr(all="ignore")
    try:
        assert nr.seterr(**old) == {"divide": "ignore", "over": "ignore", "under": "ignore", "invalid": "ignore"}
    finally:
        nr.seterr(**old)
    with pytest.raises(ValueError):
        nr.seterr(divide="loud")

    @nr.errstate(invalid="ignore")
    def quiet():
        return nr.geterr()["invalid"]

    assert quiet() == "ignore" and nr.geterr()["invalid"] == "warn"


def test_printoptions():
    a = nr.array([1.23456, 2.0])
    with nr.printoptions(precision=2) as opts:
        assert opts["precision"] == 2 and str(a) == "[1.23 2.  ]"
    assert str(a) == "[1.23456 2.     ]" and nr.get_printoptions()["precision"] == 8
    assert nr.array2string(nr.array([1.0, 2.5]), separator=", ") == "[1. , 2.5]"
    assert nr.array_repr(nr.array([1.0, 2.25]), precision=1) == "array([1. , 2.2])"
    assert nr.array_str(nr.arange(3)) == "[0 1 2]"
    with nr.printoptions(threshold=5, edgeitems=1):
        assert str(nr.arange(10)) == "[0 ... 9]"
    with nr.printoptions(sign="+"):
        assert str(nr.array([1.0])) == "[+1.]"
    with pytest.raises(ValueError):
        nr.set_printoptions(legacy="1.13")
    with pytest.raises(ValueError):
        nr.set_printoptions(sign="x")


def test_out_of_range_python_int_comparisons():
    a = nr.array([1, 2], dtype="int8")
    assert (a < 300).tolist() == [True, True] and (a == -300).tolist() == [False, False]
    assert (300 > a).tolist() == [True, True] and bool(nr.int8(5) < 1000)
    assert (nr.array([0, 2**64 - 1], dtype="uint64") > -1).tolist() == [True, True]
    with pytest.raises(OverflowError, match="out of bounds for int8"):
        a + 300
