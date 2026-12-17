"""``numpy.random``: not ported to the native array yet (Phase C)."""


def __getattr__(name):
    raise AttributeError(f"numers.random.{name} is not implemented yet")
