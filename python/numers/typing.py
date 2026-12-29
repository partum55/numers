"""``numpy.typing``: the types for annotations, ``ArrayLike``, ``DTypeLike``, ``NDArray`` and ``Array0D`` to ``Array4D``."""

from collections.abc import Buffer as _Buffer
from collections.abc import Sequence as _Sequence
from typing import Any as _Any
from typing import Protocol as _Protocol
from typing import runtime_checkable as _runtime_checkable

from ._numers import Array as _Array
from ._numers import dtype as _dtype
from ._scalars import generic as _generic

__all__ = ["Array0D", "Array1D", "Array2D", "Array3D", "Array4D", "ArrayLike", "DTypeLike", "NBitBase", "NDArray"]  # noqa: F822  (NBitBase warns, below)


@_runtime_checkable
class _SupportsArray(_Protocol):
    """An object with NumPy's ``__array__``."""

    def __array__(self): ...


@_runtime_checkable
class _SupportsDType(_Protocol):
    """An object with a ``dtype``."""

    @property
    def dtype(self): ...


type NDArray[ScalarT: _generic] = _Array[tuple[_Any, ...], _dtype[ScalarT]]
type Array0D[ScalarT: _generic] = _Array[tuple[()], _dtype[ScalarT]]
type Array1D[ScalarT: _generic] = _Array[tuple[int], _dtype[ScalarT]]
type Array2D[ScalarT: _generic] = _Array[tuple[int, int], _dtype[ScalarT]]
type Array3D[ScalarT: _generic] = _Array[tuple[int, int, int], _dtype[ScalarT]]
type Array4D[ScalarT: _generic] = _Array[tuple[int, int, int, int], _dtype[ScalarT]]
type ArrayLike = (_Array | _generic | _Buffer | _SupportsArray | _Sequence[_Any] | bool | int | float | complex | str
             | bytes)
type DTypeLike = type[_Any] | _dtype[_Any] | _SupportsDType | tuple[_Any, _Any] | list[_Any] | dict[str, _Any] | str | None


class _NBitBase:
    """The precision of a number, for annotations only: a class of more bits is a base of those of fewer."""

    def __init_subclass__(cls):
        if cls.__module__ != __name__:
            raise TypeError('cannot inherit from final class "NBitBase"')
        super().__init_subclass__()


class _128Bit(_NBitBase):
    """128 bits."""


class _96Bit(_128Bit):
    """96 bits."""


class _64Bit(_96Bit):
    """64 bits."""


class _32Bit(_64Bit):
    """32 bits."""


class _16Bit(_32Bit):
    """16 bits."""


class _8Bit(_16Bit):
    """8 bits."""


_NBitBase.__name__ = _NBitBase.__qualname__ = "NBitBase"


def __getattr__(name):
    if name == "NBitBase":
        import warnings
        warnings.warn("`NBitBase` is deprecated and will be removed from numpy.typing in the future. Use "
                      "`@typing.overload` or a `TypeVar` with a scalar-type as upper bound, instead. (deprecated in "
                      "NumPy 2.3)", DeprecationWarning, stacklevel=2)
        return _NBitBase
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return __all__
