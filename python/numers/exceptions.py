"""NumPy's exceptions and warnings."""

__all__ = ["AxisError", "ComplexWarning", "DTypePromotionError", "ModuleDeprecationWarning", "RankWarning",
           "TooHardError", "VisibleDeprecationWarning"]


class AxisError(ValueError, IndexError):
    """An axis that the array does not have: ``AxisError(axis, ndim, msg_prefix)`` or ``AxisError(message)``."""

    __slots__ = ("_msg", "axis", "ndim")

    def __init__(self, axis, ndim=None, msg_prefix=None):
        self._msg = msg_prefix
        self.axis, self.ndim = axis, ndim
        if ndim is msg_prefix is None:
            self._msg, self.axis = axis, None

    def __str__(self):
        if self.axis is self.ndim is None:
            return self._msg
        msg = f"axis {self.axis} is out of bounds for array of dimension {self.ndim}"
        return msg if self._msg is None else f"{self._msg}: {msg}"


class DTypePromotionError(TypeError):
    """Two dtypes have no common dtype."""


class TooHardError(RuntimeError):
    """The problem needs more than ``max_work`` (``numpy.shares_memory``)."""


class RankWarning(RuntimeWarning):
    """The least-squares fit of a polynomial is poorly conditioned."""


class ComplexWarning(RuntimeWarning):
    """A cast from complex to real numbers drops the imaginary parts."""


class ModuleDeprecationWarning(DeprecationWarning):
    """A whole module is deprecated."""


class VisibleDeprecationWarning(UserWarning):
    """A deprecation that is shown by default, unlike ``DeprecationWarning``."""
