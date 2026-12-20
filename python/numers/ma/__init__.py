"""``numpy.ma``: masked arrays on the Rust core. Use it as ``import numers.ma as ma``."""

from . import core, extras
from .core import *
from .core import __all__ as _core_all
from .extras import *
from .extras import __all__ as _extras_all

__all__ = ["core", "extras", *_core_all, *_extras_all]  # noqa: PLE0604


def test(*args, **kwargs):
    raise NotImplementedError("numers.ma.test: run the numers test suite instead")
