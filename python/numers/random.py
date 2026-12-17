"""``numpy.random``: ``Generator``, ``PCG64`` and ``SeedSequence`` on the core's NumPy-exact streams.

The same seed gives the same numbers as NumPy. Only PCG64 is ported: the legacy ``RandomState``
(MT19937) and the module-level ``seed``/``rand``/``randn`` functions raise ``AttributeError``.
"""

import abc as _abc

from ._numers import PCG64, Generator, SeedSequence

__all__ = ["BitGenerator", "Generator", "PCG64", "SeedSequence", "default_rng"]


class BitGenerator(_abc.ABC):
    """Base of the bit generators; ``PCG64`` is the one numers has."""


BitGenerator.register(PCG64)


def default_rng(seed=None):
    """A ``Generator`` on ``PCG64(seed)``; a ``Generator`` passes through, a bit generator is wrapped."""
    if isinstance(seed, Generator):
        return seed
    if isinstance(seed, BitGenerator):
        return Generator(seed)
    return Generator(PCG64(seed))


def __getattr__(name):
    raise AttributeError(f"numers.random.{name} is not implemented yet")
