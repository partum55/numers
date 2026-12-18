"""NumPy's exceptions that numers raises."""


class AxisError(ValueError, IndexError):
    """An axis that the array does not have."""


class RankWarning(RuntimeWarning):
    """The least-squares fit of a polynomial is poorly conditioned."""
