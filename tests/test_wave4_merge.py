"""What broke when wave 4 was merged."""

import pytest

import numers as nr


class Takes:
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return ufunc.__name__


@pytest.mark.parametrize("value", ["nr.arange(2)", "nr.float64(1)", "nr.timedelta64(1, 'm')"])
def test_operators_hand_over_to_array_ufunc(value):
    x = eval(value)
    assert x + Takes() == "add" and Takes() + x == "add"


def test_a_registered_dtype_is_not_read_as_bytes():
    rational = pytest.importorskip("numpy._core._rational_tests").rational
    with pytest.raises(TypeError, match="user-defined"):
        nr.array(rational(1, 2))


def test_assert_masked_records():
    a = nr.ma.array([(1, 1.0), (2, 2.0)], dtype="i4,f4")
    nr.testing.assert_array_equal(a[[]], a[:0])
