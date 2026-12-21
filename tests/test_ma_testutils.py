"""numers.ma.testutils: the assertions of numpy.ma.testutils on numers' arrays and masked arrays."""

import numers as nr
import pytest
from numers.ma import testutils as t

ma = nr.ma


def test_masked_elements_are_not_compared():
    a, b = ma.array([1, 2, 3], mask=[0, 1, 0]), ma.array([1, 5, 3], mask=[0, 1, 0])
    t.assert_equal(a, b)
    t.assert_array_equal(a, b)
    t.assert_almost_equal(a, b)
    t.assert_mask_equal(a.mask, b.mask)
    t.assert_equal({"k": [a, 1.5]}, {"k": [b, 1.5]})


def test_differences_raise():
    a = ma.array([1, 2, 3], mask=[0, 1, 0])
    with pytest.raises(AssertionError):
        t.assert_equal(a, ma.array([1, 2, 4], mask=[0, 1, 0]))
    with pytest.raises(AssertionError):
        t.assert_array_less(nr.asarray([1, 2]), nr.asarray([2, 2]))
    with pytest.raises(AssertionError):
        t.fail_if_equal(a, a)
    t.fail_if_equal(a, ma.array([9, 9, 9]))


def test_plain_arrays_and_scalars():
    t.assert_equal(nr.asarray([1.0, nr.nan]), nr.asarray([1.0, nr.nan]))
    t.assert_equal(2, 2)
    with pytest.raises(AssertionError):
        t.assert_equal(2, 3)
    nr.testing.assert_array_almost_equal_nulp(nr.asarray([1.0]), nr.asarray([1.0 + 2**-52]))
