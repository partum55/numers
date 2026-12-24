"""``numpy.random.bit_generator``: the base of the bit generators, and what they are seeded from."""

import abc as _abc

from .._numers import BitGenerator, SeedSequence

__all__ = ["BitGenerator", "ISeedSequence", "ISpawnableSeedSequence", "SeedSequence", "SeedlessSeedSequence"]


class ISeedSequence(_abc.ABC):
    """The interface of seed sequences."""

    @_abc.abstractmethod
    def generate_state(self, n_words, dtype="uint32"):
        """``n_words`` words of ``uint32`` or ``uint64`` to seed a bit generator with."""


class ISpawnableSeedSequence(ISeedSequence):
    """The interface of seed sequences that can make independent children."""

    @_abc.abstractmethod
    def spawn(self, n_children):
        """A list of ``n_children`` new seed sequences."""


class SeedlessSeedSequence(ISpawnableSeedSequence):
    """A seed sequence for bit generators that need no seed: it has no state to give."""

    def generate_state(self, n_words, dtype="uint32"):
        """Raises ``NotImplementedError``."""
        raise NotImplementedError("seedless SeedSequences cannot generate state")

    def spawn(self, n_children):
        """``n_children`` times this one."""
        if n_children < 0:
            raise ValueError("n_children must be non-negative")
        return [self] * n_children


ISpawnableSeedSequence.register(SeedSequence)
