"""``numpy.random.mtrand``: the legacy ``RandomState`` and its functions, those of ``numers.random``."""

from . import _METHODS, RandomState, _rand, get_bit_generator, ranf, sample, seed, set_bit_generator

globals().update({name: getattr(_rand, name) for name in _METHODS})

__all__ = ["RandomState", "get_bit_generator", "ranf", "sample", "seed", "set_bit_generator",  # noqa: PLE0604
           *_METHODS]
