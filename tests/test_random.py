"""numers.random: the same seeds give NumPy's streams (goldens from NumPy 2.5; the oracle test
compares every distribution against NumPy when it is installed)."""

import importlib.util
import warnings

import pytest

import numers as nr
from numers import random as rnd

r = rnd.default_rng


def test_seeds_and_state():
    assert r(0).random(2).tolist() == [0.6369616873214543, 0.2697867137638703]
    assert r(42).random(2).tolist() == [0.7739560485559633, 0.4388784397520523]
    assert r(2**100).random(2).tolist() == [0.004225874802662788, 0.20898922226448657]
    assert r([1, 2, 3]).random(2).tolist() == [0.6704722626516632, 0.1110146366693816]
    assert r(rnd.SeedSequence(5)).integers(0, 100, 4).tolist() == [67, 80, 2, 80]
    g = r(42)
    assert g.bit_generator.state == {
        "bit_generator": "PCG64",
        "state": {"state": 274674114334540486603088602300644985544,
                  "inc": 332724090758049132448979897138935081983},
        "has_uint32": 0, "uinteger": 0}
    g.random(3)
    assert g.bit_generator.state["state"]["state"] == 302602671330392952913379056849247414473
    saved = g.bit_generator.state
    first = g.random()
    g.bit_generator.state = saved
    assert g.random() == first
    with pytest.raises(ValueError):
        g.bit_generator.state = {**saved, "bit_generator": "MT19937"}
    assert r(g) is g and isinstance(g.bit_generator, rnd.BitGenerator)
    assert repr(g).startswith("Generator(PCG64) at 0x")
    with pytest.raises(TypeError):
        rnd.SeedSequence(1.5)
    with pytest.raises(ValueError):
        rnd.SeedSequence(-1)


def test_seed_sequence_and_spawn():
    ss = rnd.SeedSequence(42)
    assert ss.entropy == 42 and ss.spawn_key == () and ss.pool_size == 4
    assert ss.pool.tolist() == [1662858758, 128880814, 1875164712, 753753205]
    assert ss.generate_state(2, "uint64").tolist() == [11465652750463011511, 15382171918060459190]
    kids = ss.spawn(2)
    assert ss.n_children_spawned == 2 and kids[1].spawn_key == (1,)
    assert kids[1].generate_state(2).tolist() == [4091952314, 31242083]
    assert repr(ss) == "SeedSequence(\n    entropy=42,\n    n_children_spawned=2,\n)"
    assert [c.random() for c in r(42).spawn(2)] == [0.9167441575549085, 0.4674907799518424]
    assert isinstance(rnd.SeedSequence().entropy, int)


def test_jumped_advance_raw():
    assert rnd.Generator(rnd.PCG64(42).jumped()).random() == 0.7561611153965418
    assert rnd.Generator(rnd.PCG64(42).advance(10)).random() == 0.37079802423258124
    assert rnd.PCG64(42).random_raw(2).tolist() == [14276969152011380360, 8095878257575067585]
    assert rnd.PCG64(42).random_raw() == 14276969152011380360
    assert r(42).bytes(5) == b"\x88&\xd9\x16\xcd"


def test_uniform_normal_integer_streams():
    assert r(42).integers(-10, 10, 6).tolist() == [-9, 5, 3, -2, -2, 7]
    u8 = r(42).integers(0, 256, 5, dtype="uint8")
    assert u8.dtype == nr.uint8 and u8.tolist() == [136, 38, 217, 22, 205]
    assert r(42).integers(0, 1, 6, endpoint=True, dtype=bool).tolist() == [False] * 3 + [True] + [False] * 2
    assert r(42).random(3, dtype="float32").tolist() == [0.08925092220306396, 0.7739560008049011, 0.6545714735984802]
    assert r(42).standard_normal(3, dtype=nr.float32).tolist() == [
        0.14190717041492462, -1.6685079336166382, -1.3321080207824707]
    assert r(42).standard_normal(3).tolist() == [0.30471707975443135, -1.0399841062404955, 0.7504511958064572]
    assert r(42).normal([0, 10], 2.0).tolist() == [0.6094341595088627, 7.920031787519009]
    assert r(42).standard_exponential(3).tolist() == [2.4042086039659947, 2.3361896558244535, 2.384760999874255]
    out = nr.zeros(3)
    assert r(42).standard_normal(out=out) is out and out.tolist() == r(42).standard_normal(3).tolist()
    with pytest.raises(TypeError):
        r(42).random(out=nr.zeros(3, dtype="float32"))


def test_return_types():
    g = r(1)
    assert type(g.random()) is float and type(g.normal()) is float and type(g.poisson(3)) is int
    assert type(g.integers(5)) is nr.int64 and type(g.integers(2, dtype=bool)) is bool
    assert type(g.choice(5)) is int and type(g.choice([1.0, 2.0])) is nr.float64
    assert g.normal(size=()).shape == () and isinstance(g.integers(5, size=()), nr.Array)
    assert g.random(0).shape == (0,) and g.normal(size=(2, 3)).shape == (2, 3)


def test_shuffle_permutation_choice():
    x = list(range(6))
    r(42).shuffle(x)
    assert x == [3, 2, 5, 4, 1, 0]
    a = nr.arange(6).reshape(3, 2)
    r(42).shuffle(a)
    assert a.tolist() == [[4, 5], [2, 3], [0, 1]]
    assert r(42).permuted(nr.arange(6).reshape(2, 3), axis=1).tolist() == [[2, 1, 0], [3, 5, 4]]
    assert r(42).permutation(5).tolist() == [4, 2, 3, 1, 0]
    assert r(42).choice(5, 3, replace=False).tolist() == [4, 0, 3]
    assert r(42).choice([10, 20, 30], 4, p=[0.1, 0.1, 0.8]).tolist() == [30, 30, 30, 30]


def test_distributions():
    assert r(42).binomial(10, 0.3, 5).tolist() == [4, 3, 5, 4, 1]
    assert r(42).poisson(4.0, 5).tolist() == [6, 3, 6, 8, 1]
    assert r(42).hypergeometric(500, 400, 300, 3).tolist() == [168, 164, 162]
    assert r(42).geometric(0.2, 4).tolist() == [11, 11, 11, 2]
    assert r(42).gamma(0.5, size=3).tolist() == [0.8045001461315131, 1.2802929678223112, 0.008869372855151365]
    assert r(42).beta(2.0, 3.0, 2).tolist() == [0.33841183847153383, 0.41040972646061824]
    assert r(42).dirichlet([1, 2], 1).tolist() == [[0.7865850744181714, 0.2134149255818285]]
    assert r(42).multivariate_normal([0.0, 1.0], [[2.0, 0.5], [0.5, 1.0]], 2, method="cholesky").tolist() == [
        [0.4309350268754409, 0.13491770340829878], [1.061298259008599, 2.1451422944581804]]
    assert r(42).multivariate_normal([0.0, 1.0], [[2.0, 0.5], [0.5, 1.0]], (4, 3)).shape == (4, 3, 2)
    with pytest.raises(ValueError):
        r(42).normal(0, -1)
    with pytest.raises(ValueError), warnings.catch_warnings():
        warnings.simplefilter("error")
        r(42).multivariate_normal([0, 0], [[1, 2], [2, 1]], check_valid="raise")
    with pytest.warns(RuntimeWarning):
        r(42).multivariate_normal([0, 0], [[1, 2], [2, 1]])


def test_legacy_api_absent():
    for name in ("RandomState", "seed", "rand", "randn", "MT19937"):
        with pytest.raises(AttributeError):
            getattr(rnd, name)


ORACLE = {
    "random": ((), {}), "random32": ("random", (), {"dtype": "float32"}),
    "standard_normal": ((), {}), "standard_normal32": ("standard_normal", (), {"dtype": "float32"}),
    "standard_exponential": ((), {}), "standard_cauchy": ((), {}), "standard_t": ((3.0,), {}),
    "standard_gamma": ((0.3,), {}), "standard_gamma1": ("standard_gamma", (1.0,), {}),
    "normal": ((1.0, 2.0), {}), "uniform": ((-1, 3), {}), "exponential": ((2.0,), {}),
    "gamma": ((0.5, 2.0), {}), "gamma3": ("gamma", (3.0,), {}), "beta": ((0.5, 0.7), {}),
    "beta1": ("beta", (1.0, 3.0), {}), "chisquare": ((2.0,), {}), "chisquare3": ("chisquare", (3.0,), {}),
    "f": ((3.0, 5.0), {}), "gumbel": ((0, 1), {}), "laplace": ((0, 1), {}),
    "logistic": ((0, 1), {}), "lognormal": ((0, 1), {}),
    "noncentral_chisquare": ((3.0, 2.0), {}), "noncentral_chisquare_small": ("noncentral_chisquare", (0.5, 2.0), {}),
    "noncentral_f": ((3.0, 5.0, 2.0), {}),
    "pareto": ((3.0,), {}), "power": ((3.0,), {}), "rayleigh": ((2.0,), {}),
    "triangular": ((0, 1, 3), {}), "vonmises": ((0.5, 2.0), {}), "wald": ((1.0, 2.0), {}),
    "weibull": ((1.5,), {}), "binomial": ((1000, 0.4), {}), "binomial_small": ("binomial", (10, 0.3), {}),
    "negative_binomial": ((5, 0.5), {}), "poisson": ((50.0,), {}), "poisson_small": ("poisson", (3.0,), {}),
    "zipf": ((2.0,), {}), "geometric": ((0.3,), {}), "geometric_search": ("geometric", (0.6,), {}),
    "hypergeometric": ((20, 5000, 4000), {}), "hypergeometric_urn": ("hypergeometric", (10, 5, 7), {}),
    "logseries": ((0.6,), {}),
    "integers": ((-5, 2**40), {}), "integers8": ("integers", (-5, 100), {"dtype": "int8"}),
    "choice": ((100,), {"replace": False}), "choice_p": ("choice", ([1.5, 2.5, 3.5],), {"p": [0.2, 0.5, 0.3]}),
    "dirichlet": (([1.0, 2.0, 3.0],), {}), "dirichlet_small": ("dirichlet", ([0.05, 0.02, 0.08],), {}),
    "multinomial": ((10, [0.2, 0.3, 0.5]), {}),
    "multivariate_hypergeometric": (([5, 10, 15, 200], 180), {}),
    "multivariate_normal": (([0.0, 1.0], [[2.0, 0.5], [0.5, 1.0]]), {"method": "cholesky"}),
}


@pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="NumPy oracle")
@pytest.mark.parametrize("label", sorted(ORACLE))
def test_matches_numpy_oracle(label):
    import numpy as np

    spec = ORACLE[label]
    name, args, kw = spec if len(spec) == 3 else (label, *spec)
    for seed in (0, 7, 12345):
        got = getattr(r(seed), name)(*args, size=40, **kw)
        want = getattr(np.random.default_rng(seed), name)(*args, size=40, **kw)
        assert got.tolist() == want.tolist() and got.dtype.name == want.dtype.name
