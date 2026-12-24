"""``numpy.ma``: masked arrays on the Rust core. Use it as ``import numers.ma as ma``."""

from . import core, extras
from .core import *
from .core import __all__ as _core_all
from .extras import *
from .extras import __all__ as _extras_all

__all__ = ["core", "extras", *_core_all, *_extras_all]  # noqa: PLE0604


def test(*args, **kwargs):
    raise NotImplementedError("numers.ma.test: run the numers test suite instead")


def _fill_docs(namespace):
    """NumPy's page in the docstrings that do not name it, and a line for the functions that have none."""
    for name in __all__:
        f = namespace[name]
        doc = (getattr(f, "__doc__", None) or f"``numpy.ma.{name}`` for masked arrays.").strip()
        if not callable(f) or isinstance(f, core.MaskedArray) or "https://numpy.org" in doc:
            continue
        try:
            f.__doc__ = f"{doc}\n\nSee https://numpy.org/doc/stable/reference/generated/numpy.ma.{name}.html"
        except (AttributeError, TypeError):
            pass


_fill_docs(globals())


def __getattr__(name):
    # ``numers.ma.testutils`` loads on first use, as NumPy's does, to keep ``unittest`` out of ``import numers``.
    if name == "testutils":
        import importlib
        return importlib.import_module(".testutils", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
