"""NumPy's ``numpy.lib``: the parts numers has."""

from .._missing import missing as _missing
from . import array_utils, format, introspect, mixins, npyio, recfunctions, scimath, stride_tricks
from ._arrayterator import Arrayterator
from ._version import NumpyVersion

__all__ = ["Arrayterator", "NumpyVersion", "add_docstring", "add_newdoc", "array_utils", "format", "introspect",
           "mixins", "npyio", "recfunctions", "scimath", "stride_tricks"]


def add_docstring(obj, docstring):
    """Gives ``obj`` a docstring if it has none and can have one.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.add_docstring.html"""
    if getattr(obj, "__doc__", None):
        raise RuntimeError(f"{obj!r} already has a docstring")
    try:
        obj.__doc__ = docstring
    except (AttributeError, TypeError):
        raise TypeError(f"cannot set a docstring for {obj!r}") from None


def add_newdoc(place, obj, doc, warn_on_python=True):
    """``add_docstring`` for the name ``obj`` in the module ``place``; ``doc`` may name attributes too.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.add_newdoc.html"""
    import importlib
    target = getattr(importlib.import_module(place), obj)
    if isinstance(doc, str):
        add_docstring(target, doc.strip())
        return
    for name, text in [doc] if isinstance(doc, tuple) else doc:
        add_docstring(getattr(target, name), text.strip())


def __getattr__(name):
    raise _missing(__name__, name)
