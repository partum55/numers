"""Assertions for masked arrays, as ``numpy.ma.testutils`` has them: masks first, then the unmasked values.

A port of NumPy's module (BSD licence) onto numers: an array here is a ``numers.Array`` or a masked array.
"""

import operator
from unittest import TestCase

import numers as _np
from numers.testing import assert_, assert_allclose, assert_array_almost_equal_nulp, assert_raises, build_err_msg
from numers.testing import assert_array_compare as _assert_array_compare

from .core import MaskedArray, filled, getmask, mask_or, masked, masked_array, nomask

__all__ = [
    "TestCase",
    "almost",
    "approx",
    "assert_",
    "assert_allclose",
    "assert_almost_equal",
    "assert_array_almost_equal",
    "assert_array_almost_equal_nulp",
    "assert_array_approx_equal",
    "assert_array_compare",
    "assert_array_equal",
    "assert_array_less",
    "assert_close",
    "assert_equal",
    "assert_equal_records",
    "assert_mask_equal",
    "assert_not_equal",
    "assert_raises",
    "fail_if_array_equal",
]

_ARRAYS = (_np.Array, MaskedArray)


def _is_array(x):
    """Our arrays, and anything else that converts to one (another library's array, say)."""
    if isinstance(x, (type, _np.dtype)):
        return False
    return isinstance(x, _ARRAYS) or (hasattr(x, "__array__") and not isinstance(x, (str, bytes)))


def approx(a, b, fill_value=True, rtol=1e-5, atol=1e-8):
    """Whether the elements of ``a`` and ``b`` agree to the tolerances; masked ones agree if ``fill_value``."""
    m = mask_or(getmask(a), getmask(b))
    d1, d2 = filled(a), filled(b)
    x = filled(masked_array(d1, copy=False, mask=m), fill_value).astype(_np.float64)
    y = filled(masked_array(d2, copy=False, mask=m), 1).astype(_np.float64)
    return _np.less_equal(_np.absolute(x - y), atol + rtol * _np.absolute(y)).ravel()


def almost(a, b, decimal=6, fill_value=True):
    """Whether the elements of ``a`` and ``b`` agree to ``decimal`` places; masked ones agree if ``fill_value``."""
    m = mask_or(getmask(a), getmask(b))
    d1, d2 = filled(a), filled(b)
    x = filled(masked_array(d1, copy=False, mask=m), fill_value).astype(_np.float64)
    y = filled(masked_array(d2, copy=False, mask=m), 1).astype(_np.float64)
    return (_np.around(_np.abs(x - y), decimal) <= 10.0 ** (-decimal)).ravel()


def _assert_equal_on_sequences(actual, desired, err_msg=""):
    assert_equal(len(actual), len(desired), err_msg)
    for k in range(len(desired)):
        assert_equal(actual[k], desired[k], f"item={k!r}\n{err_msg}")


def assert_equal_records(a, b):
    """Raises ``AssertionError`` unless two record arrays are equal, field by field."""
    assert_equal(a.dtype, b.dtype)
    for f in a.dtype.names:
        af, bf = operator.getitem(a, f), operator.getitem(b, f)
        if not (af is masked) and not (bf is masked):
            assert_equal(af, bf)


def assert_equal(actual, desired, err_msg=""):
    """Raises ``AssertionError`` unless two items are equal: masks first, then the unmasked values."""
    if isinstance(desired, dict):
        if not isinstance(actual, dict):
            raise AssertionError(repr(type(actual)))  # noqa: TRY004  (as NumPy raises)
        assert_equal(len(actual), len(desired), err_msg)
        for k in desired:
            if k not in actual:
                raise AssertionError(f"{k} not in {actual}")
            assert_equal(actual[k], desired[k], f"key={k!r}\n{err_msg}")
        return
    if isinstance(desired, (list, tuple)) and isinstance(actual, (list, tuple)):
        return _assert_equal_on_sequences(actual, desired, err_msg="")
    if not (_is_array(actual) or _is_array(desired)):
        msg = build_err_msg([actual, desired], err_msg)
        if not desired == actual:
            raise AssertionError(msg)
        return
    if (actual is masked) != (desired is masked):
        raise ValueError(build_err_msg([actual, desired], err_msg, header="", names=("x", "y")))
    if not isinstance(actual, MaskedArray):
        actual = _np.asanyarray(actual)
    if not isinstance(desired, MaskedArray):
        desired = _np.asanyarray(desired)
    if actual.dtype.char == "S" and desired.dtype.char == "S":
        return _assert_equal_on_sequences(actual.tolist(), desired.tolist(), err_msg="")
    return assert_array_equal(actual, desired, err_msg)


def fail_if_equal(actual, desired, err_msg=""):
    """Raises ``AssertionError`` if two items are equal."""
    if isinstance(desired, dict):
        if not isinstance(actual, dict):
            raise AssertionError(repr(type(actual)))  # noqa: TRY004  (as NumPy raises)
        fail_if_equal(len(actual), len(desired), err_msg)
        for k in desired:
            if k not in actual:
                raise AssertionError(repr(k))
            fail_if_equal(actual[k], desired[k], f"key={k!r}\n{err_msg}")
        return
    if isinstance(desired, (list, tuple)) and isinstance(actual, (list, tuple)):
        fail_if_equal(len(actual), len(desired), err_msg)
        for k in range(len(desired)):
            fail_if_equal(actual[k], desired[k], f"item={k!r}\n{err_msg}")
        return
    if _is_array(actual) or _is_array(desired):
        return fail_if_array_equal(actual, desired, err_msg)
    if not desired != actual:
        raise AssertionError(build_err_msg([actual, desired], err_msg))


assert_not_equal = fail_if_equal


def assert_almost_equal(actual, desired, decimal=7, err_msg="", verbose=True):
    """Raises ``AssertionError`` unless ``abs(desired - actual) < 0.5 * 10**(-decimal)``, unmasked elements only."""
    if _is_array(actual) or _is_array(desired):
        return assert_array_almost_equal(actual, desired, decimal=decimal, err_msg=err_msg, verbose=verbose)
    if not round(abs(desired - actual), decimal) == 0:
        raise AssertionError(build_err_msg([actual, desired], err_msg=err_msg, verbose=verbose))


assert_close = assert_almost_equal


def assert_array_compare(comparison, x, y, err_msg="", verbose=True, header="", fill_value=True):
    """Raises ``AssertionError`` unless ``comparison(x, y)`` holds wherever neither is masked."""
    m = mask_or(getmask(x), getmask(y))
    x = masked_array(x, copy=False, mask=m, keep_mask=False, subok=False)
    y = masked_array(y, copy=False, mask=m, keep_mask=False, subok=False)
    if (x is masked) != (y is masked):
        raise ValueError(build_err_msg([x, y], err_msg=err_msg, verbose=verbose, header=header, names=("x", "y")))
    return _assert_array_compare(comparison, x.filled(fill_value), y.filled(fill_value), err_msg=err_msg,
                                 verbose=verbose, header=header)


def assert_array_equal(x, y, err_msg="", verbose=True):
    """Raises ``AssertionError`` unless two masked arrays are equal wherever neither is masked."""
    assert_array_compare(operator.__eq__, x, y, err_msg=err_msg, verbose=verbose, header="Arrays are not equal")


def fail_if_array_equal(x, y, err_msg="", verbose=True):
    """Raises ``AssertionError`` if two masked arrays are equal everywhere neither is masked."""
    def compare(x, y):
        return not _np.all(approx(x, y))
    assert_array_compare(compare, x, y, err_msg=err_msg, verbose=verbose, header="Arrays are not equal")


def assert_array_approx_equal(x, y, decimal=6, err_msg="", verbose=True):
    """Raises ``AssertionError`` unless two masked arrays agree to ``decimal`` significant digits."""
    def compare(x, y):
        return approx(x, y, rtol=10.0 ** -decimal)
    assert_array_compare(compare, x, y, err_msg=err_msg, verbose=verbose, header="Arrays are not almost equal")


def assert_array_almost_equal(x, y, decimal=6, err_msg="", verbose=True):
    """Raises ``AssertionError`` unless two masked arrays agree to ``decimal`` decimal places."""
    def compare(x, y):
        return almost(x, y, decimal)
    assert_array_compare(compare, x, y, err_msg=err_msg, verbose=verbose, header="Arrays are not almost equal")


def assert_array_less(x, y, err_msg="", verbose=True):
    """Raises ``AssertionError`` unless ``x < y`` wherever neither is masked."""
    assert_array_compare(operator.__lt__, x, y, err_msg=err_msg, verbose=verbose,
                         header="Arrays are not less-ordered")


def assert_mask_equal(m1, m2, err_msg=""):
    """Raises ``AssertionError`` unless two masks are equal."""
    if m1 is nomask:
        assert_(m2 is nomask)
    if m2 is nomask:
        assert_(m1 is nomask)
    assert_array_equal(m1, m2, err_msg=err_msg)
