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


def build_err_msg(arrays, err_msg, header="Items are not equal:", verbose=True, names=("ACTUAL", "DESIRED"),
                  precision=8):
    """The message of a failed assertion: ``header``, ``err_msg`` and the ``repr`` of each of ``arrays``."""
    from . import Array, array_repr
    msg = ["\n" + header]
    err_msg = str(err_msg)
    if err_msg:
        if "\n" not in err_msg and len(err_msg) < 79 - len(header):
            msg = [msg[0] + " " + err_msg]
        else:
            msg.append(err_msg)
    if verbose:
        for name, a in zip(names, arrays):
            try:
                r = array_repr(a, precision=precision) if isinstance(a, Array) else repr(a)
            except Exception as exc:  # noqa: BLE001  (any repr may fail)
                r = f"[repr failed for <{type(a).__name__}>: {exc}]"
            if r.count("\n") > 3:
                r = "\n".join(r.splitlines()[:3]) + "..."
            msg.append(f" {name}: {r}")
    return "\n".join(msg)


def assert_array_compare(comparison, x, y, err_msg="", verbose=True, header="", precision=6, equal_nan=True,
                         equal_inf=True, *, strict=False, names=("ACTUAL", "DESIRED")):
    """Raises ``AssertionError`` unless ``comparison(x, y)`` holds everywhere; NaNs (and infinities of one
    sign) in the same places agree."""
    from . import asanyarray, isinf, isnan, isnat, logical_and, logical_or
    x, y = asanyarray(x), asanyarray(y)
    if x.shape != y.shape and (strict or (x.ndim and y.ndim)):
        raise AssertionError(build_err_msg([x, y], err_msg + f"\n(shapes {x.shape}, {y.shape} mismatch)",
                                           verbose=verbose, header=header, names=names, precision=precision))
    ok = asanyarray(comparison(x, y))
    if ok.shape != x.shape and ok.size == x.size:
        ok = ok.reshape(x.shape)
    if equal_nan and x.dtype.kind in "mM" and x.dtype.kind == y.dtype.kind:
        ok = logical_or(ok, logical_and(isnat(x), isnat(y)))
    if x.dtype.kind in "fc" and y.dtype.kind in "fc":
        if equal_nan:
            ok = logical_or(ok, logical_and(isnan(x), isnan(y)))
        if equal_inf:
            ok = logical_or(ok, logical_and(isinf(x), x == y))
    if not bool(ok.all()):
        bad = int(ok.size - ok.sum())
        raise AssertionError(build_err_msg([x, y], err_msg + f"\nMismatched elements: {bad} / {ok.size}",
                                           verbose=verbose, header=header, names=names, precision=precision))


def assert_array_almost_equal_nulp(x, y, nulp=1):
    """Raises ``AssertionError`` unless ``x`` and ``y`` are within ``nulp`` units in the last place."""
    from . import abs as _abs
    from . import asarray, maximum, spacing
    x, y = asarray(x), asarray(y)
    ref = nulp * spacing(maximum(_abs(x), _abs(y)))
    if not bool((_abs(x - y) <= ref).all()):
        raise AssertionError(f"Arrays are not equal to {nulp} ULP (max is {float((_abs(x - y) / ref).max()) * nulp:g})")
