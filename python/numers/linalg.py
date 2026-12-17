"""``numpy.linalg``: only its exception so far (Phase C ports the functions)."""


class LinAlgError(ValueError):
    """A linear algebra error, such as a singular matrix."""


def __getattr__(name):
    raise AttributeError(f"numers.linalg.{name} is not implemented yet")
