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
    """A one-line docstring and NumPy's page for the generated functions that have none."""
    for name, f in list(namespace.items()):
        if name.startswith("_") or not callable(f) or isinstance(f, type) or (f.__doc__ or "").strip():
            continue
        try:
            f.__doc__ = (f"`numpy.ma.{name}` for masked arrays.\n\n"
                         f"See https://numpy.org/doc/stable/reference/generated/numpy.ma.{name}.html")
        except (AttributeError, TypeError):
            pass


_fill_docs(globals())


def __getattr__(name):
    # ``numers.ma.testutils`` loads on first use, as NumPy's does, to keep ``unittest`` out of ``import numers``.
    if name == "testutils":
        import importlib
        return importlib.import_module(".testutils", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
