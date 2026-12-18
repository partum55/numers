"""numers.testing and small utilities (expected values checked against NumPy 2.x)."""

import pytest

import numers as nr


def test_testing_assertions():
    with pytest.raises(AssertionError, match="Arrays are not equal") as e:
        nr.testing.assert_array_equal([1, 2], [1, 3])
    assert "Mismatched elements: 1 / 2 (50%)" in str(e.value)
    with pytest.raises(AssertionError, match="Not equal to tolerance rtol=1e-07, atol=0"):
        nr.testing.assert_allclose([1.0], [1.1])
    with pytest.raises(AssertionError, match="Items are not equal to 7 significant digits"):
        nr.testing.assert_approx_equal(1.0, 1.1)
    with pytest.raises(AssertionError, match="strictly ordered"):
        nr.testing.assert_array_less([2], [1])
    with pytest.raises(AssertionError, match="almost equal to 7 decimals"):
        nr.testing.assert_almost_equal([1.0], [1.1])
    nr.testing.assert_allclose([1.0], [1.0 + 1e-9])
    nr.testing.assert_equal([1, (2, 3)], [1, (2, 3)])
    nr.testing.assert_array_max_ulp(nr.array([1.0]), nr.array([1.0]))
    with nr.testing.assert_raises(ZeroDivisionError):
        1 / 0


def test_formatting():
    assert nr.base_repr(255, 16) == "FF" and nr.base_repr(5, 2, padding=3) == "000101"
    assert nr.binary_repr(-3, width=4) == "1101"
    assert nr.format_float_positional(0.1 + 0.2) == "0.30000000000000004"
    assert nr.format_float_positional(1.5, precision=3, unique=False) == "1.500"
    assert nr.format_float_scientific(1234.5, precision=2) == "1.23e+03"


def test_dtype_queries():
    assert nr.isfortran(nr.ones((2, 3)).T) and nr.isscalar(3) and not nr.isscalar([3])
    assert nr.isdtype(nr.float64, "real floating") and nr.isdtype(nr.int8, ("integral", "bool"))
    assert nr.issubdtype(nr.float32, nr.floating) and not nr.issubdtype(nr.int8, nr.inexact)
    assert nr.issubdtype(nr.float32, nr.inexact) and nr.issubdtype("int32", nr.signedinteger)
    assert nr.issubdtype(nr.floating, nr.inexact)
    assert nr.promote_types("int8", "uint8") == nr.dtype("int16")
    assert not nr.can_cast("float64", "float32") and nr.can_cast("float64", "float32", "same_kind")
    assert nr.can_cast(nr.arange(3), "float64")
    assert nr.result_type(nr.arange(3, dtype="int8"), 1.0) == nr.dtype("float64")
    assert nr.result_type(nr.int16(1), nr.float32(1)) == nr.dtype("float32")


def test_callables():
    assert list(nr.ndindex(2, 2)) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert nr.apply_along_axis(lambda r: r.sum(), 1, nr.arange(6).reshape(2, 3)).tolist() == [3, 12]
    assert nr.apply_along_axis(lambda r: r * 2, 0, nr.arange(6).reshape(2, 3)).tolist() == [[0, 2, 4], [6, 8, 10]]
    assert nr.apply_over_axes(nr.sum, nr.arange(24).reshape(2, 3, 4), [0, 2]).tolist() == [[[60], [92], [124]]]
    assert nr.vectorize(lambda a, b: a + b)([1, 2], 3).tolist() == [4, 5]
    assert nr.vectorize(lambda a: a * 1.5)(nr.arange(3).reshape(3, 1)).tolist() == [[0.0], [1.5], [3.0]]
    x, y = nr.vectorize(lambda a: (a, a * 2))([1, 2])
    assert x.tolist() == [1, 2] and y.tolist() == [2, 4]
