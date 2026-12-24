"""``numpy.random`` on the core's NumPy-exact streams: the same seed gives the same numbers as NumPy.

- ``default_rng`` and ``Generator``, on ``PCG64``, ``PCG64DXSM``, ``MT19937``, ``Philox`` or ``SFC64``, with
  ``SeedSequence``.
- The legacy API: ``RandomState``, and ``seed``, ``rand``, ``randn``, ``randint``, ``normal``, ... as
  functions on one global ``RandomState`` that threads can share.
"""

from .._missing import missing as _missing
from .._numers import MT19937, PCG64, PCG64DXSM, SFC64, BitGenerator, Generator, Philox, RandomState, SeedSequence

_rand = RandomState()

_METHODS = [
    "beta", "binomial", "bytes", "chisquare", "choice", "dirichlet", "exponential", "f", "gamma", "geometric",
    "get_state", "gumbel", "hypergeometric", "laplace", "logistic", "lognormal", "logseries", "multinomial",
    "multivariate_normal", "negative_binomial", "noncentral_chisquare", "noncentral_f", "normal", "pareto",
    "permutation", "poisson", "power", "rand", "randint", "randn", "random", "random_integers", "random_sample",
    "rayleigh", "set_state", "shuffle", "standard_cauchy", "standard_exponential", "standard_gamma",
    "standard_normal", "standard_t", "triangular", "uniform", "vonmises", "wald", "weibull", "zipf",
]
globals().update({name: getattr(_rand, name) for name in _METHODS})
ranf = sample = _rand.random_sample

__all__ = ["BitGenerator", "Generator", "MT19937", "PCG64", "PCG64DXSM", "Philox", "RandomState", "SFC64",
           "SeedSequence", "bit_generator", "default_rng", "get_bit_generator", "mtrand", "ranf", "sample", "seed",
           "set_bit_generator", *_METHODS]


def default_rng(seed=None):
    """A ``Generator`` on ``PCG64(seed)``. A ``Generator`` passes through; a bit generator, or that of a
    ``RandomState``, is wrapped."""
    if isinstance(seed, Generator):
        return seed
    if isinstance(seed, RandomState):
        seed = seed._bit_generator
    if isinstance(seed, BitGenerator):
        return Generator(seed)
    return Generator(PCG64(seed))


def seed(seed=None):
    """Reseeds the global ``RandomState`` behind the functions of this module."""
    bits = _rand._bit_generator
    if isinstance(bits, MT19937):
        _rand.seed(seed)
    else:
        _rand.set_state(type(bits)(seed).state)


def get_bit_generator():
    """The bit generator of the global ``RandomState``."""
    return _rand._bit_generator


def set_bit_generator(bitgen):
    """Makes the global ``RandomState`` draw from ``bitgen``."""
    _rand._set_bit_generator(bitgen)


from . import bit_generator, mtrand


def __getattr__(name):
    raise _missing(__name__, name)
