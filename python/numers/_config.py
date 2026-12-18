"""Floating-point error handling and print options: thread-local state of the Rust core."""

import contextlib as _contextlib

from . import _numers as _n

_KINDS = ("divide", "over", "under", "invalid")


def geterr():
    """How floating-point errors are handled on this thread, as a dict."""
    return dict(zip(_KINDS, _n._geterr()))


def seterr(all=None, divide=None, over=None, under=None, invalid=None):
    """Sets how floating-point errors are handled; returns the previous settings."""
    given = dict(zip(_KINDS, (divide, over, under, invalid)))
    if all is not None:
        given = {k: all if v is None else v for k, v in given.items()}
    return dict(zip(_KINDS, _n._seterr(**given)))


def geterrcall():
    """The function called for floating-point errors set to ``'call'``."""
    import numers
    return numers._errcall


def seterrcall(func):
    """Sets the function called as ``func(kind, flag)`` for errors set to ``'call'``; returns the old one."""
    import numers
    if func is not None and not callable(func):
        raise ValueError("Only callable can be used as callback")
    old, numers._errcall = numers._errcall, func
    return old


_unset = object()


class errstate(_contextlib.ContextDecorator):
    """``with errstate(divide='ignore'):`` sets error handling for a block (or a decorated function)."""

    def __init__(self, *, call=_unset, all=None, divide=None, over=None, under=None, invalid=None):
        self._call = call
        self._kw = dict(all=all, divide=divide, over=over, under=under, invalid=invalid)

    def __enter__(self):
        self._old = seterr(**self._kw)
        if self._call is not _unset:
            self._oldcall = seterrcall(self._call)

    def __exit__(self, *exc):
        seterr(**self._old)
        if self._call is not _unset:
            seterrcall(self._oldcall)


_bufsize = 8192


def getbufsize():
    """The buffer size of ufuncs, for compatibility: numers' loops do not use one."""
    return _bufsize


def setbufsize(size):
    """Sets what ``getbufsize`` returns (nothing else changes); gives the old value."""
    import operator
    global _bufsize
    size = operator.index(size)
    if size < 0:
        raise ValueError("buffer size must be non-negative")
    if size > 10e6:
        raise ValueError(f"Buffer size, {size}, is too big")
    if size < 5:
        raise ValueError(f"Buffer size, {size}, is too small")
    if size % 16 != 0:
        raise ValueError(f"Buffer size, {size}, is not a multiple of 16")
    old, _bufsize = _bufsize, size
    return old


def show_config(mode="stdout"):
    """Prints how numers was built, or returns it as a dict with ``mode='dicts'``."""
    import platform
    import sys
    from importlib import metadata
    if mode not in ("stdout", "dicts"):
        raise AttributeError(f"Invalid `mode`, use one of: stdout, dicts (got {mode!r})")
    try:
        version = metadata.version("numers")
    except metadata.PackageNotFoundError:
        version = "unknown"
    config = {"numers": {"version": version, "language": "rust", "blas": "none (Rust kernels)"},
              "Machine Information": {"cpu": platform.machine(), "system": platform.system().lower(),
                                      "endian": sys.byteorder},
              "Python Information": {"path": sys.executable, "version": platform.python_version()}}
    if mode == "dicts":
        return config
    for title, items in config.items():
        print(f"{title}:")
        for name, value in items.items():
            print(f"  {name}: {value}")


def show_runtime():
    """Prints the numers, Python and system versions in use."""
    import platform
    import sys
    print(f"numers {show_config('dicts')['numers']['version']}\nPython {sys.version}\n{platform.platform()}")


def get_printoptions():
    """The current print options, as a dict."""
    return _n._get_printoptions()


def set_printoptions(precision=None, threshold=None, edgeitems=None, linewidth=None, suppress=None, nanstr=None,
                     infstr=None, formatter=None, sign=None, floatmode=None, *, legacy=None, override_repr=None):
    """Sets how arrays print on this thread (NumPy 2 printing; ``legacy`` and ``formatter`` are not ported)."""
    if legacy not in (None, False):
        raise ValueError("numers: legacy printing modes are not supported")
    if formatter is not None or override_repr is not None:
        raise NotImplementedError("numers: formatter= and override_repr= are not supported")
    if threshold is not None and threshold != threshold:  # NaN, as NumPy's 'never summarize'
        raise ValueError("threshold must be non-NAN, try sys.maxsize for untruncated representation")
    _n._set_printoptions(precision, threshold, edgeitems, linewidth, suppress, nanstr, infstr, sign, floatmode)


@_contextlib.contextmanager
def printoptions(*args, **kwargs):
    """``with printoptions(precision=2):`` sets print options for a block."""
    old = get_printoptions()
    set_printoptions(*args, **kwargs)
    try:
        yield get_printoptions()
    finally:
        _n._set_printoptions(*(old[k] for k in ("precision", "threshold", "edgeitems", "linewidth", "suppress",
                                                "nanstr", "infstr", "sign", "floatmode")))


def array2string(a, max_line_width=None, precision=None, suppress_small=None, separator=" ", prefix="", *,
                 threshold=None, edgeitems=None, sign=None, floatmode=None, legacy=None):
    """The elements of ``a`` in brackets, as ``str(a)`` with these options."""
    with printoptions(precision=precision, threshold=threshold, edgeitems=edgeitems, linewidth=max_line_width,
                      suppress=suppress_small, sign=sign, floatmode=floatmode, legacy=legacy):
        return _n._array2string(a, separator, prefix)


def array_repr(arr, max_line_width=None, precision=None, suppress_small=None):
    """``repr(arr)`` with these print options."""
    from . import asarray
    with printoptions(precision=precision, linewidth=max_line_width, suppress=suppress_small):
        return repr(asarray(arr))


def array_str(a, max_line_width=None, precision=None, suppress_small=None):
    """``str(a)`` with these print options."""
    from . import asarray
    with printoptions(precision=precision, linewidth=max_line_width, suppress=suppress_small):
        return str(asarray(a))
