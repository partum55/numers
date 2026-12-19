"""``numpy.testing``: assertions with NumPy's messages, computed by the Rust core."""

import unittest as _unittest

from . import _numers as _n

_PLAIN = (dict, str, bytes, type, type(None), _n.dtype)  # compared as a whole, never as arrays


def _check(msg, err_msg):
    if msg is not None:
        raise AssertionError(msg if not err_msg else f"{msg}\n {err_msg}")


def assert_array_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    """Raises ``AssertionError`` unless the arrays are equal; NaNs equal each other."""
    _check(_n._assert("array_equal", actual, desired, strict=strict), err_msg)


def assert_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    """``assert_array_equal``, also for nested lists, strings, dicts and other objects."""
    if isinstance(desired, _PLAIN) or isinstance(actual, _PLAIN):
        if actual != desired:
            raise AssertionError(err_msg or f"{actual!r} != {desired!r}")
        return
    if isinstance(desired, (list, tuple)) and isinstance(actual, (list, tuple)) and len(actual) == len(desired):
        for a, d in zip(actual, desired):
            assert_equal(a, d, err_msg, verbose, strict=strict)
        return
    assert_array_equal(actual, desired, err_msg, verbose, strict=strict)


def assert_allclose(actual, desired, rtol=1e-07, atol=0, equal_nan=True, err_msg="", verbose=True, *, strict=False):
    """Raises ``AssertionError`` unless ``|actual - desired| <= atol + rtol * |desired|`` everywhere."""
    _check(_n._assert("allclose", actual, desired, rtol, atol, equal_nan, strict), err_msg)


def assert_almost_equal(actual, desired, decimal=7, err_msg="", verbose=True):
    """Raises ``AssertionError`` unless the values agree to about ``decimal`` decimal places."""
    _check(_n._assert("almost_equal", actual, desired, decimal=decimal), err_msg)


def assert_array_almost_equal(actual, desired, decimal=6, err_msg="", verbose=True):
    """Raises ``AssertionError`` unless the arrays agree to about ``decimal`` decimal places."""
    _check(_n._assert("almost_equal", actual, desired, decimal=decimal), err_msg)


def assert_array_less(x, y, err_msg="", verbose=True, *, strict=False):
    """Raises ``AssertionError`` unless ``x < y`` everywhere."""
    _check(_n._assert("array_less", x, y, strict=strict), err_msg)


def assert_approx_equal(actual, desired, significant=7, err_msg="", verbose=True):
    """Raises ``AssertionError`` unless two numbers agree to ``significant`` digits."""
    _check(_n._assert("approx_equal", actual, desired, decimal=significant), err_msg)


def assert_array_max_ulp(a, b, maxulp=1, dtype=None):
    """Raises ``AssertionError`` if elements are more than ``maxulp`` floating-point numbers apart."""
    _check(_n._assert("max_ulp", a, b, rtol=float(maxulp), dtype=dtype), "")


def assert_raises(exception_class, *args, **kwargs):
    """``assert_raises(Error, f, *args)``, or a context manager without ``f``."""
    case = _unittest.TestCase()
    if not args:
        return case.assertRaises(exception_class)
    return case.assertRaises(exception_class, *args, **kwargs)


def assert_raises_regex(exception_class, expected_regexp, *args, **kwargs):
    """``assert_raises`` whose error message must also match ``expected_regexp``."""
    return _unittest.TestCase().assertRaisesRegex(exception_class, expected_regexp, *args, **kwargs)


def assert_(val, msg=""):
    """Raises ``AssertionError`` with ``msg`` unless ``val`` is true."""
    if not val:
        raise AssertionError(msg() if callable(msg) else msg)
