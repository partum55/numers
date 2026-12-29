"""``numpy.testing``: assertions with NumPy's messages, computed by the Rust core, and helpers of test suites."""

import contextlib as _contextlib
import gc as _gc
import os as _os
import pathlib as _pathlib
import platform as _platform
import re as _re
import subprocess as _subprocess
import sys as _sys
import sysconfig as _sysconfig
import unittest as _unittest
import warnings as _warnings
from unittest import SkipTest, TestCase  # noqa: F401  (names of numpy.testing)

from . import _numers as _n
from ._missing import missing as _missing

NUMPY_ROOT = _pathlib.Path(__file__).parent
IS_INSTALLED = "site-packages" in NUMPY_ROOT.parts or "dist-packages" in NUMPY_ROOT.parts
IS_EDITABLE = not IS_INSTALLED
IS_WASM = _platform.machine() in ("wasm32", "wasm64")
IS_PYPY = _sys.implementation.name == "pypy"
IS_PYSTON = hasattr(_sys, "pyston_version_info")
IS_MUSL = "musl" in (_sysconfig.get_config_var("HOST_GNU_TYPE") or "")
IS_64BIT = _sys.maxsize > 2**32
HAS_REFCOUNT = hasattr(_sys, "getrefcount") and not IS_PYSTON
HAS_LAPACK64 = False  # numers has no LAPACK
IS_IOS = _sys.platform == "ios"
HAS_SUBPROCESSES = getattr(_subprocess, "_can_fork_exec", True) and _sys.platform != "android"
BLAS_SUPPORTS_FPE = True  # nor BLAS: its own products report floating-point errors
NOGIL_BUILD = bool(_sysconfig.get_config_var("Py_GIL_DISABLED"))
verbose = 0


class KnownFailureException(Exception):
    """Marks a test that is known to fail."""


class IgnoreException(Exception):
    """Ignored on purpose."""


_PLAIN = (dict, str, bytes, type, type(None), _n.dtype)  # compared as a whole, never as arrays


def _plain(x, other):
    """Whether ``x`` is compared as a whole: a string is not when ``other`` is an array of strings."""
    if isinstance(x, (str, bytes)) and getattr(getattr(other, "dtype", None), "kind", None) in ("S", "U"):
        return False
    return isinstance(x, _PLAIN)


def _is_array(x):
    """Whether ``x`` is an array, of numers or of another library (and not a class of arrays)."""
    if isinstance(x, type):
        return False
    return isinstance(x, _n.Array) or (hasattr(x, "__array__") and getattr(x, "ndim", 0) > 0)


def _check(msg, err_msg):
    if msg is not None:
        head, gap, rest = msg.partition("\n\n")  # NumPy puts its text between the header and the differences
        raise AssertionError(msg if not err_msg else f"{head}\n{err_msg}\n{rest}" if gap else f"{msg}\n {err_msg}")


def _assert_arrays(kind, actual, desired, *args, strict=False, **kwargs):
    """The message of a failed comparison of the core, or ``None``. As in NumPy, what is masked in either
    masked array is not compared."""
    ma = _sys.modules.get("numers.ma")
    records = any(getattr(getattr(x, "dtype", None), "names", None) for x in (actual, desired))  # a mask per field
    if ma is not None and not records and (isinstance(actual, ma.MaskedArray) or isinstance(desired, ma.MaskedArray)):
        from . import asarray, broadcast_arrays
        hidden = ma.getmaskarray(actual) | ma.getmaskarray(desired)
        actual, desired, hidden = broadcast_arrays(asarray(ma.getdata(actual)), asarray(ma.getdata(desired)), hidden)
        actual, desired = actual[~hidden], desired[~hidden]
    msg = _n._assert(kind, actual, desired, *args, strict=strict, **kwargs)
    if msg is not None:  # the core knows no subclasses
        for name, x in (("ACTUAL", actual), ("DESIRED", desired)):
            if isinstance(x, _n.Array) and type(x) is not _n.Array:
                msg = msg.replace(f" {name}: array(", f" {name}: {type(x).__name__}(")
    return msg


def assert_array_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    """Raises ``AssertionError`` unless the arrays are equal; NaNs equal each other."""
    _check(_assert_arrays("array_equal", actual, desired, strict=strict), err_msg)


def _equal_scalars(actual, desired):
    """Whether two objects that are not arrays are equal: NaN equals NaN and NaT NaT, but 0.0 not -0.0."""
    from . import isnan, isnat, isscalar, signbit
    if isinstance(actual, complex) or isinstance(desired, complex):
        try:
            return (_equal_scalars(actual.real, desired.real) and _equal_scalars(actual.imag, desired.imag))
        except AttributeError:
            return False
    if isscalar(actual) != isscalar(desired):
        return False
    try:
        if isnat(actual) and isnat(desired):
            return type(actual) is type(desired)
    except (TypeError, ValueError, NotImplementedError):
        pass
    try:
        if isnan(actual) and isnan(desired):
            return True
        if actual == 0 and desired == 0:
            return bool(signbit(actual) == signbit(desired))
    except (TypeError, ValueError, NotImplementedError, OverflowError):
        pass
    return bool(actual == desired)


def assert_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    """``assert_array_equal``, also for nested lists, strings, dicts and other objects."""
    if isinstance(desired, dict):
        if not isinstance(actual, dict):
            raise AssertionError(repr(type(actual)))  # noqa: TRY004
        assert_equal(len(actual), len(desired), err_msg, verbose)
        for k in desired:
            if k not in actual:
                raise AssertionError(repr(k))
            assert_equal(actual[k], desired[k], f"key={k!r}\n{err_msg}", verbose)
    elif isinstance(desired, (list, tuple)) and isinstance(actual, (list, tuple)):
        assert_equal(len(actual), len(desired), err_msg, verbose)
        for k, (a, d) in enumerate(zip(actual, desired)):
            assert_equal(a, d, f"item={k!r}\n{err_msg}", verbose)
    elif ((_is_array(actual) or _is_array(desired))
          and not _plain(actual, desired) and not _plain(desired, actual)):
        assert_array_equal(actual, desired, err_msg, verbose, strict=strict)
    elif not _equal_scalars(actual, desired):
        raise AssertionError(build_err_msg([actual, desired], err_msg, verbose=verbose))


def assert_allclose(actual, desired, rtol=1e-07, atol=0, equal_nan=True, err_msg="", verbose=True, *, strict=False):
    """Raises ``AssertionError`` unless ``|actual - desired| <= atol + rtol * |desired|`` everywhere."""
    if any(getattr(getattr(x, "dtype", None), "kind", None) == "m" for x in (atol, actual)):  # times
        from . import isclose
        if not isclose(actual, desired, rtol=rtol, atol=atol, equal_nan=equal_nan).all():
            raise AssertionError(build_err_msg([actual, desired], err_msg, verbose=verbose, header=(
                f"Not equal to tolerance rtol={rtol:g}, atol={atol}")))
        return
    _check(_assert_arrays("allclose", actual, desired, rtol, atol, equal_nan, strict=strict), err_msg)


def assert_almost_equal(actual, desired, decimal=7, err_msg="", verbose=True):
    """Raises ``AssertionError`` unless the values agree to about ``decimal`` decimal places."""
    from . import imag, iscomplexobj, real
    # Part by part, as NumPy does, so that a NaN in one does not excuse the other.
    complex_ = iscomplexobj(actual) or iscomplexobj(desired)
    for part in (real, imag) if complex_ else (lambda x: x,):
        _check(_assert_arrays("almost_equal", part(actual), part(desired), decimal=decimal), err_msg)


def assert_array_almost_equal(actual, desired, decimal=6, err_msg="", verbose=True):
    """Raises ``AssertionError`` unless the arrays agree to about ``decimal`` decimal places."""
    _check(_assert_arrays("almost_equal", actual, desired, decimal=decimal), err_msg)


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
    sign) must be in the same places, where they agree."""
    from . import asanyarray, isnat, logical_and, logical_or
    x, y = asanyarray(x), asanyarray(y)

    def fail(why):
        raise AssertionError(build_err_msg([x, y], f"{err_msg}\n{why}", verbose=verbose, header=header, names=names,
                                           precision=precision))

    same = _n._same_locations(x, y, equal_nan, equal_inf, strict)
    if isinstance(same, str):
        fail(same)
    ok = asanyarray(comparison(x, y))
    if ok.shape != same.shape and ok.size == same.size:
        ok = ok.reshape(same.shape)
    if equal_nan and x.dtype.kind in "mM" and x.dtype.kind == y.dtype.kind:
        ok = logical_or(ok, logical_and(isnat(x), isnat(y)))
    ok = logical_or(ok, same)
    if not bool(ok.all()):
        fail(f"Mismatched elements: {int(ok.size - ok.sum())} / {ok.size}")


def assert_array_almost_equal_nulp(x, y, nulp=1):
    """Raises ``AssertionError`` unless ``x`` and ``y`` are within ``nulp`` units in the last place."""
    _check(_n._assert("nulp", x, y, rtol=float(nulp)), "")


def print_assert_equal(test_string, actual, desired):
    """Raises ``AssertionError`` with ``test_string`` and both objects unless they are equal.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.print_assert_equal.html"""
    if not actual == desired:  # noqa: SIM201  (as given: `!=` may differ)
        from pprint import pformat
        raise AssertionError(f"{test_string} failed\nACTUAL: \n{pformat(actual)}\nDESIRED: \n{pformat(desired)}\n")


def assert_string_equal(actual, desired):
    """Raises ``AssertionError`` with the lines that differ unless two strings are equal.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_string_equal.html"""
    for s in (actual, desired):
        if not isinstance(s, str):
            raise AssertionError(repr(type(s)))  # noqa: TRY004
    if actual != desired:
        import difflib
        diff = difflib.Differ().compare(actual.splitlines(True), desired.splitlines(True))
        text = "".join(line for line in diff if not line.startswith("  ")).rstrip()
        raise AssertionError(f"Differences in strings:\n{text}")


def _guarded(context, args, kwargs):
    """The context itself, or ``args[0]`` called in it with the other arguments."""
    if not args:
        return context(None)
    func, *args = args
    with context(func.__name__):
        return func(*args, **kwargs)


def _calling(name):
    return "" if name is None else f" when calling {name}"


_OLD = ("NumPy warning suppression and assertion utilities are deprecated. Use warnings.catch_warnings, "
        "warnings.filterwarnings, pytest.warns, or pytest.filterwarnings instead. (Deprecated NumPy 2.4)")


def assert_warns(warning_class, *args, **kwargs):
    """``assert_warns(Warning, f, *args)`` fails unless ``f`` warns; a context manager without ``f``.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_warns.html"""
    _warnings.warn(_OLD, DeprecationWarning, stacklevel=2)
    if not args and kwargs:
        raise RuntimeError("assert_warns does not use 'match' kwarg, use pytest.warns instead" if "match" in kwargs
                           else "assert_warns(...) needs at least one arg")

    @_contextlib.contextmanager
    def context(name):
        with suppress_warnings(_warn=False) as sup:
            log = sup.record(warning_class)
            yield
            if not log:
                raise AssertionError("No warning raised" + _calling(name))

    return _guarded(context, args, kwargs)


def assert_no_warnings(*args, **kwargs):
    """``assert_no_warnings(f, *args)`` fails if ``f`` warns; a context manager without ``f``.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_no_warnings.html"""
    @_contextlib.contextmanager
    def context(name):
        with _warnings.catch_warnings(record=True) as log:
            _warnings.simplefilter("always")
            yield
            if log:
                raise AssertionError(f"Got warnings{_calling(name)}: {[w.message for w in log]}")

    return _guarded(context, args, kwargs)


def break_cycles():
    """Collects garbage, so that reference cycles are gone.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.break_cycles.html"""
    for _ in range(5 if IS_PYPY else 1):
        _gc.collect()


def assert_no_gc_cycles(*args, **kwargs):
    """``assert_no_gc_cycles(f, *args)`` fails if ``f`` leaves reference cycles; a context manager without ``f``.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_no_gc_cycles.html"""
    @_contextlib.contextmanager
    def context(name):
        if not HAS_REFCOUNT:
            yield
            return
        assert_(_gc.isenabled())
        _gc.disable()
        flags = _gc.get_debug()
        try:
            if all(_gc.collect() for _ in range(100)):
                raise RuntimeError("Unable to fully collect garbage - perhaps a __del__ method is creating more "
                                   "reference cycles?")
            _gc.set_debug(_gc.DEBUG_SAVEALL)
            yield
            count, found = _gc.collect(), _gc.garbage[:]
        finally:
            _gc.garbage.clear()
            _gc.set_debug(flags)
            _gc.enable()
        if count:
            shown = "".join(f"\n  {type(o).__name__} object with id={id(o)}:\n    {o!r}" for o in found)
            raise AssertionError(f"Reference cycles were found{_calling(name)}: {count} objects were collected, of "
                                 f"which {len(found)} are shown below:{shown}")

    if not args:
        return context(None)
    func, *args = args
    with context(func.__name__):
        func(*args, **kwargs)  # the result must not outlive the call


@_contextlib.contextmanager
def tempdir(*args, **kwargs):
    """A context manager with a new directory, removed at the end; takes the arguments of ``tempfile.mkdtemp``.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.tempdir.html"""
    import shutil
    import tempfile
    path = tempfile.mkdtemp(*args, **kwargs)
    try:
        yield path
    finally:
        shutil.rmtree(path)


@_contextlib.contextmanager
def temppath(*args, **kwargs):
    """A context manager with the path of a new file, removed at the end; takes the arguments of
    ``tempfile.mkstemp``.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.temppath.html"""
    import tempfile
    fd, path = tempfile.mkstemp(*args, **kwargs)
    _os.close(fd)
    try:
        yield path
    finally:
        _os.remove(path)


class clear_and_catch_warnings(_warnings.catch_warnings):
    """``warnings.catch_warnings`` that also forgets which warnings ``modules`` have shown.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.clear_and_catch_warnings.html"""

    class_modules = ()

    def __init__(self, record=False, modules=()):
        self.modules = set(modules).union(self.class_modules)
        self._shown = {}
        super().__init__(record=record)

    def __enter__(self):
        for mod in self.modules:
            if hasattr(mod, "__warningregistry__"):
                self._shown[mod] = mod.__warningregistry__.copy()
                mod.__warningregistry__.clear()
        return super().__enter__()

    def __exit__(self, *exc_info):
        super().__exit__(*exc_info)
        for mod in self.modules:
            if hasattr(mod, "__warningregistry__"):
                mod.__warningregistry__.clear()
                mod.__warningregistry__.update(self._shown.get(mod, {}))


class suppress_warnings:
    """A context manager and decorator that hides the warnings given to ``filter`` and logs those given to
    ``record``; it shows the others by ``forwarding_rule``: ``always``, ``once``, ``module`` or ``location``.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.suppress_warnings.html"""

    _RULES = {"always": None, "once": 2, "module": 3, "location": 4}  # noqa: RUF012  (parts of a signature)

    def __init__(self, forwarding_rule="always", _warn=True):
        if _warn:
            _warnings.warn(_OLD, DeprecationWarning, stacklevel=2)
        if forwarding_rule not in self._RULES:
            raise ValueError("unsupported forwarding rule.")
        self._rule, self._entered, self._suppressions = self._RULES[forwarding_rule], False, []

    def _show_always(self, category, message, module):
        """Makes Python hand the warnings to ``_showwarning``, whether shown before or not."""
        if module is None:
            _warnings.filterwarnings("always", category=category, message=message)
        else:
            _warnings.filterwarnings("always", category=category, message=message,
                                     module=_re.escape(module.__name__) + "$")

    def _add(self, category, message, module, log):
        entry = category, message, _re.compile(message, _re.IGNORECASE), module, log
        if self._entered:
            self._show_always(category, message, module)
            self._inner.append(entry)
        else:
            self._suppressions.append(entry)
        return log

    def filter(self, category=Warning, message="", module=None):
        """Hides warnings of ``category`` whose text matches ``message``, those of ``module`` if given."""
        self._add(category, message, module, None)

    def record(self, category=Warning, message="", module=None):
        """Like ``filter``; the warnings go to the list it returns, and to ``log``."""
        return self._add(category, message, module, [])

    def __enter__(self):
        if self._entered:
            raise RuntimeError("cannot enter suppress_warnings twice.")
        self._show = _warnings.showwarning
        self._catch = _warnings.catch_warnings()
        self._catch.__enter__()
        self._entered, self._inner, self._seen, self.log = True, [], set(), []
        for category, message, _, module, log in self._suppressions:
            if log is not None:
                log.clear()
            self._show_always(category, message, module)
        _warnings.showwarning = self._showwarning
        return self

    def __exit__(self, *exc_info):
        _warnings.showwarning = self._show
        self._catch.__exit__(*exc_info)
        self._entered = False
        del self._show, self._catch

    def _showwarning(self, message, category, filename, lineno, *args, **kwargs):
        for cat, _, pattern, module, log in reversed(self._suppressions + self._inner):
            if (issubclass(category, cat) and pattern.match(str(message.args[0]))
                    and (module is None or module.__file__.startswith(filename))):
                if log is not None:
                    w = _warnings.WarningMessage(message, category, filename, lineno, **kwargs)
                    self.log.append(w)
                    log.append(w)
                return
        if self._rule is not None:
            signature = (message.args, category, filename, lineno)[:self._rule]
            if signature in self._seen:
                return
            self._seen.add(signature)
        self._show(message, category, filename, lineno, *args, **kwargs)

    def __call__(self, func):
        from functools import wraps

        @wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return wrapper


def jiffies():
    """The time this process has run in user mode, in 1/100 s.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.jiffies.html"""
    return int(100 * _os.times().user)


def memusage():
    """The virtual memory of this process in bytes (Linux only).

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.memusage.html"""
    try:
        with open("/proc/self/stat") as f:
            return int(f.read().rpartition(")")[2].split()[20])
    except OSError:
        raise NotImplementedError("memusage needs /proc") from None


def measure(code_str, times=1, label=None):
    """The seconds that ``times`` runs of the code take, with the names of the caller.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.measure.html"""
    frame = _sys._getframe(1)
    names = frame.f_globals | frame.f_locals
    code = compile(code_str, f"Test name: {label} ", "exec")
    start = jiffies()
    for _ in range(times):
        exec(code, names)  # noqa: S102  (what it is for)
    return 0.01 * (jiffies() - start)


def runstring(astr, dict):
    """Runs the code ``astr`` with the names ``dict``.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.runstring.html"""
    exec(astr, dict)  # noqa: S102  (what it is for)


def rundocs(filename=None, raise_on_error=True):
    """Runs the doctests of a Python file, that of the caller by default.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.rundocs.html"""
    import doctest
    from importlib.util import module_from_spec, spec_from_file_location
    filename = filename or _sys._getframe(1).f_globals["__file__"]
    spec = spec_from_file_location(_pathlib.Path(filename).stem, filename)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    runner, failed = doctest.DocTestRunner(verbose=False), []
    for test in doctest.DocTestFinder().find(module):
        runner.run(test, out=failed.append if raise_on_error else None)
    if failed and raise_on_error:
        raise AssertionError("Some doctests failed:\n" + "\n".join(failed))


def decorate_methods(cls, decorator, testmatch=None):
    """Applies ``decorator`` to the methods of ``cls`` whose names match, by default those with ``test``.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.decorate_methods.html"""
    pattern = _re.compile(testmatch or rf"(?:^|[\\b_\.{_os.sep}-])[Tt]est")
    for name, f in list(vars(cls).items()):
        if callable(f) and hasattr(f, "__code__") and pattern.search(name) and not name.startswith("_"):
            setattr(cls, name, decorator(f))


def check_support_sve():
    """Whether the processor has the vector instructions SVE of ARM.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.check_support_sve.html"""
    try:
        with open("/proc/cpuinfo") as f:
            return any(line.startswith("Features") and "sve" in line.split() for line in f)
    except OSError:
        return False


def run_threaded(func, max_workers=8, pass_count=False, pass_barrier=False, outer_iterations=1, prepare_args=None):
    """Calls ``func`` in ``max_workers`` threads at once, and raises what any of them raises.

    See https://numpy.org/doc/stable/reference/generated/numpy.testing.run_threaded.html"""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    for _ in range(outer_iterations):
        args = [] if prepare_args is None else list(prepare_args())
        if pass_barrier:
            args.append(threading.Barrier(max_workers))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            jobs = [pool.submit(func, *([i] if pass_count else []), *args) for i in range(max_workers)]
        for job in jobs:
            job.result()


def __getattr__(name):
    raise _missing(__name__, name)
