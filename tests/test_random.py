"""numers.random: the same seeds give NumPy's streams (goldens from NumPy 2.5; the oracle test
compares every distribution, and every method of the legacy RandomState, against NumPy when it is
installed)."""

import importlib.util
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor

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
    assert r(1).dirichlet([0.0, 0.0]).tolist() == [0.0, 0.0] and type(r(1).logseries(0)) is int
    with pytest.raises(OverflowError):
        r(42).uniform(0, float("inf"))
    with pytest.raises(ValueError):
        r(42).uniform(2, 1)
    with pytest.raises(ValueError):
        r(42).hypergeometric(2**30, 10, 20)
    with pytest.raises(ValueError):
        r(42).standard_gamma(1.0, out=nr.zeros((2, 3), order="F"))
    with pytest.raises(ValueError):
        r(42).normal(0, -1)
    with pytest.raises(ValueError), warnings.catch_warnings():
        warnings.simplefilter("error")
        r(42).multivariate_normal([0, 0], [[1, 2], [2, 1]], check_valid="raise")
    with pytest.warns(RuntimeWarning):
        r(42).multivariate_normal([0, 0], [[1, 2], [2, 1]])


def test_bit_generators():
    for name in ("PCG64DXSM", "Philox", "SFC64"):
        with pytest.raises(AttributeError):
            getattr(rnd, name)
    with pytest.raises(NotImplementedError):
        rnd.BitGenerator()
    with pytest.raises(ValueError):
        rnd.Generator(rnd.MT19937)
    with pytest.raises(AttributeError):
        rnd.Generator(5)
    mt = rnd.MT19937(42)
    assert isinstance(mt, rnd.BitGenerator) and mt.state["state"]["pos"] == 623
    assert mt.random_raw(3).tolist() == [2327846034, 3904886566, 2661450408]
    assert mt.jumped().state["state"]["key"][:2].tolist() != mt.state["state"]["key"][:2].tolist()
    g = rnd.Generator(mt)
    assert repr(g).startswith("Generator(MT19937) at 0x") and g.bit_generator is mt
    assert [type(k.bit_generator) for k in g.spawn(2)] == [rnd.MT19937] * 2
    assert rnd.RandomState(3)._bit_generator.seed_seq is None
    with pytest.raises(TypeError):
        rnd.RandomState(3)._bit_generator.spawn(1)


def test_random_state_and_pickle():
    s = rnd.RandomState(42)
    s.randn(3)
    for legacy in (True, False):
        saved = s.get_state(legacy)
        want = [s.randn(), s.rand(), s.randn()]
        s.set_state(saved)
        assert [s.randn(), s.rand(), s.randn()] == want
    assert s.get_state()[0] == "MT19937" and s.get_state()[1].dtype == nr.uint32
    for obj in (s, rnd.Generator(rnd.MT19937(1)), r(5)):
        obj.standard_normal()
        twin = pickle.loads(pickle.dumps(obj))
        assert twin.standard_normal(3).tolist() == obj.standard_normal(3).tolist()
    seq = rnd.SeedSequence(7, spawn_key=(1, 2), pool_size=5)
    seq.spawn(2)
    assert pickle.loads(pickle.dumps(seq)).state == seq.state
    with pytest.raises(ValueError):
        s.set_state(("PCG64", [0] * 624, 0))
    with pytest.raises(ValueError):
        s.set_state({"bit_generator": "MT19937"})
    with pytest.raises(TypeError):
        s.set_state(5)


def test_global_functions():
    for name in rnd._METHODS:
        assert callable(getattr(rnd, name))
    rnd.seed(42)
    assert rnd.rand() == 0.3745401188473625 == rnd.RandomState(42).random_sample()
    state = rnd.get_state()
    assert rnd.sample(2).tolist() == (rnd.set_state(state), rnd.ranf(2))[1].tolist()
    bits = rnd.get_bit_generator()
    try:
        rnd.set_bit_generator(rnd.PCG64(1))
        assert rnd.rand() == r(1).random()
        rnd.seed(2)
        assert rnd.rand() == r(2).random()
        with pytest.warns(RuntimeWarning):
            assert rnd.get_state()["bit_generator"] == "PCG64"
    finally:
        rnd.set_bit_generator(bits)


def test_threads_share_the_global_state():
    """Every draw comes out once: the threads' draws are a permutation of the sequential ones."""
    rnd.seed(1)
    want = sorted(rnd.random_sample(8 * 50 * 100).tolist())
    rnd.seed(1)
    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(lambda _: [rnd.random_sample(100).tolist() for _ in range(50)], range(8)))
    assert sorted(x for part in parts for chunk in part for x in chunk) == want


# Method, then argument tuples: scalars, arrays that broadcast, and parameters for each branch.
LEGACY = {
    "random_sample": [()], "random": [()], "tomaxint": [()], "standard_normal": [()], "standard_exponential": [()],
    "standard_cauchy": [()], "uniform": [(), (-1, 3), ([0.0, 1.0], [[2.0], [3.5]])],
    "normal": [(), (1.0, 2.0), ([0, 10, 20], 0.5)], "lognormal": [(0.1, 0.2), ([0.0, 1.0], [0.5, 0.1])],
    "exponential": [(), (2.0,), ([0.0, 1.5],)], "standard_gamma": [(0.3,), (1.0,), (4.5,), ([0.0, 0.5, 1, 9],)],
    "gamma": [(0.5, 2.0), (3.0,), ([0.5, 3.0], [[1.0], [2.0]])],
    "beta": [(0.5, 0.7), (2.0, 3.0), (1e-200, 1e-200), ([0.5, 3.0], 0.5)], "chisquare": [(1.0,), ([2.0, 7.0],)],
    "noncentral_chisquare": [(3.0, 2.0), (0.5, 30.0), (0.5, 0.0), ([0.5, 3.0], [1.0, 2.0])],
    "f": [(3.0, 5.0), ([1.0, 2.0], 4.0)], "noncentral_f": [(3.0, 5.0, 2.0), ([0.5, 2.0], 4.0, [[1.0], [0.0]])],
    "standard_t": [(3.0,), ([1.0, 30.0],)], "vonmises": [(0.5, 2.0), (3.0, 1e-9), (0.1, 1e-6), ([0.0, 3.0], 1e7)],
    "pareto": [(3.0,), ([1.0, 2.0],)], "weibull": [(1.5,), ([0.0, 2.0],)], "power": [(3.0,), ([0.5, 2.0],)],
    "laplace": [(), (0.5, [1.0, 2.0])], "gumbel": [(), (0.5, [1.0, 2.0])], "logistic": [(), (0.5, [1.0, 2.0])],
    "rayleigh": [(), ([0.5, 2.0],)], "wald": [(1.0, 2.0), ([0.1, 5.0], 2.0)],
    "triangular": [(0.1, 1.3, 3.7), ([0.0, 0.1], 0.3, [[1.1], [2.2]])],
    "poisson": [(), (3.0,), (50.0,), (1e10,), ([0.0, 4.0, 100.0],)],
    "negative_binomial": [(5, 0.5), (0.5, 0.01), ([10, 200], 0.1)], "zipf": [(2.0,), (1.1,), ([1.5, 4.0],)],
    "geometric": [(0.6,), (0.01,), ([0.1, 0.5],)], "logseries": [(0.6,), (0.999,), ([0.1, 0.9],)],
    "binomial": [(10, 0.3), (10, 0.8), (1000, 0.4), (5000, 0.9), (0, 0.5), ([10, 1000], [[0.1], [0.7]])],
    "hypergeometric": [(10, 5, 7), (5, 10, 10), (20, 5000, 4000), (500, 400, 300), ([10, 50], 60, [[5], [20]])],
    "multinomial": [(10, [0.2, 0.3, 0.5]), (1000, [0.1] * 10), (5, [1.0, 0.0])],
    "dirichlet": [([1.0, 2.0, 3.0],), ([0.05, 0.02],)],
    "randint": [(5,), (-5, 100), (0, 2**40), (3, 4), ([0, 5], [[10], [300]])],
    "choice": [(100,), ([1.5, 2.5, 3.5],)],
}


@pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="NumPy oracle")
@pytest.mark.parametrize("name", sorted(LEGACY))
def test_random_state_matches_numpy(name):
    """All argument tuples and sizes on one generator, with normal draws between them: a wrong number of
    draws or a lost cached normal breaks every later comparison."""
    import numpy as np

    ours, numpy = rnd.RandomState(1234), np.random.RandomState(1234)
    for args in LEGACY[name]:
        broadcast = name not in ("multinomial", "dirichlet", "choice") and any(isinstance(a, list) for a in args)
        for size in (None, (4, *np.broadcast_shapes(*map(np.shape, args)))) if broadcast else (None, (), 1, 7, (3, 2), 0, 300):
            got, want = (getattr(g, name)(*args, size=size) for g in (ours, numpy))
            assert nr.asarray(got).tolist() == np.asarray(want).tolist(), (args, size)
            assert type(got).__name__.replace("Array", "ndarray") == type(want).__name__, (args, size)
            assert ours.standard_normal() == numpy.standard_normal(), (args, size)


@pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="NumPy oracle")
def test_random_state_sequences_match_numpy():
    import numpy as np

    def run(m, R):
        out = []
        a = m.asarray
        for seed in (0, 42, 2**32 - 1, [1, 2, 3], a([5, 6]), a(7), None):
            s = R(seed) if seed is not None else R(m.random.MT19937(9))
            for dtype, low, high in (("int8", -128, 128), ("uint8", 3, 200), ("int16", -300, 300), ("uint16", 0, 65536),
                                     ("int32", -5, 2**31), ("uint32", 0, 2**32), ("int64", -2**63, 2**63),
                                     ("uint64", 0, 2**64), ("bool", 0, 2)):
                out.append(s.randint(low, high, 11, dtype=dtype).tolist())
                out.append(s.randint([low, low + 1], [[high], [high - 1]], dtype=dtype).tolist() if 2 < high < 2**63 else 0)
                out.append(int(s.randint(low, high, dtype=dtype)))
            out += [s.bytes(n) for n in (0, 1, 4, 13)]
            out += [s.rand(), s.rand(2, 1).tolist(), s.randn(), s.randn(3).tolist(), s.randint(1e3)]
            out += [s.permutation(8).tolist(), s.permutation(a([[1, 2], [3, 4], [5, 6]])).tolist()]
            x, y = list(range(9)), m.arange(24.0).reshape(6, 4)
            s.shuffle(x), s.shuffle(y), s.shuffle(y[:, 1])
            out += [x, y.tolist()]
            p = [0.1, 0.0, 0.4, 0.2, 0.3]
            for replace in (True, False):
                for weights in (None, p, a(p, dtype="float32")):
                    out += [s.choice(5, 4, replace, weights).tolist(), s.choice(5, (2, 2), replace, weights).tolist()]
                    out += [float(s.choice([1.5, 2, 3, 4, 5], None, replace, weights))]
            out += [s.random_sample(2).tolist()]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out += [s.random_integers(5, size=3).tolist(), s.random_integers(2, 9)]
            state = s.get_state()
            out += [state[1].tolist(), *state[2:]]
        g = m.random.Generator(m.random.MT19937(3).jumped(2))
        out += [g.random(3).tolist(), g.integers(0, 50, 5).tolist(), g.standard_normal(4).tolist(), g.random(dtype="float32"), g.bytes(3)]
        return out

    for i, (got, want) in enumerate(zip(run(nr, rnd.RandomState), run(np, np.random.RandomState), strict=True)):
        assert got == want, i


def test_legacy_multivariate_normal():
    """By shape, checks and moments: the signs of the SVD's vectors, and so the draws, are not LAPACK's."""
    mean, cov = [1.0, -2.0, 0.5], [[2.0, 0.5, 0.1], [0.5, 1.0, -0.3], [0.1, -0.3, 0.7]]
    s = rnd.RandomState(0)
    x = s.multivariate_normal(mean, cov, 200_000)
    assert x.shape == (200_000, 3) and s.multivariate_normal(mean, cov).shape == (3,)
    assert s.multivariate_normal(mean, cov, (4, 2)).shape == (4, 2, 3)
    assert abs(x.mean(axis=0) - nr.asarray(mean)).max() < 0.02
    centred = x - x.mean(axis=0)
    assert abs(centred.T @ centred / len(x) - nr.asarray(cov)).max() < 0.03
    # A diagonal covariance has no signs to choose, and the draws are NumPy's: the plain normals, scaled.
    got = rnd.RandomState(7).multivariate_normal([0.0, 1.0], [[4.0, 0.0], [0.0, 1.0]], 3)
    want = rnd.RandomState(7).standard_normal((3, 2)) * nr.asarray([2.0, 1.0]) + nr.asarray([0.0, 1.0])
    assert abs(abs(got - nr.asarray([0.0, 1.0])) - abs(want - nr.asarray([0.0, 1.0]))).max() < 1e-12
    with pytest.warns(RuntimeWarning, match="not symmetric positive-semidefinite"):
        s.multivariate_normal([0, 0], [[1, 2], [2, 1]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.multivariate_normal([0, 0], [[1, 2], [2, 1]], check_valid="ignore")
    with pytest.raises(ValueError):
        s.multivariate_normal([0, 0], [[1, 0], [0, 1]], check_valid="maybe")


BAD = [
    ("normal", (0, -1)), ("normal", (0, [1, -1])), ("exponential", (-0.0,)), ("beta", (0, 1)), ("gamma", (1, -1)),
    ("poisson", (-1,)), ("poisson", ([1.0, float("nan")],)), ("poisson", (1e30,)), ("binomial", (-1, 0.5)),
    ("binomial", (1, 1.5)), ("binomial", ([1, 2], [0.5, float("nan")])), ("negative_binomial", (1, -0.1)),
    ("zipf", (1.0,)), ("geometric", (0.0,)), ("geometric", ([0.5, 2.0],)), ("logseries", (1.0,)),
    ("hypergeometric", (1, 1, 5)), ("hypergeometric", (-1, 2, 1)), ("hypergeometric", (3, 3, 0)),
    ("triangular", (2, 1, 3)), ("triangular", (1, 4, 3)), ("triangular", (1, 1, 1)), ("dirichlet", ([0, 1],)),
    ("multinomial", (5, [0.8, 0.8, 0.1])), ("multinomial", (-1, [1.0])), ("randint", (0,)), ("randint", (5, 5)),
    ("randint", (0, 300, None, "uint8")), ("randint", (-1, 3, None, "uint8")), ("choice", (0,)), ("choice", ([],)),
    ("choice", (3, 4, False)), ("choice", (2, 1, True, [0.5])), ("choice", (2, 1, True, [0.5, 0.6])),
    ("choice", (2, 1, True, [1.5, -0.5])), ("choice", (2, 1, True, [float("nan"), 1])), ("choice", (2, -1)),
    ("choice", (2, 2, False, [1, 0])), ("choice", ([[1, 2]],)), ("normal", ([1, 2], 1, 1)), ("seed", (-1,)),
    ("seed", ([],)), ("seed", ([2**32],)), ("seed", ([[1]],)), ("rand", (-1,)),
    ("multivariate_normal", ([0], [[1, 0], [0, 1]])), ("multivariate_normal", ([[0]], [[1]])),
    ("multivariate_normal", ([0, 0], [[1, 2], [2, 1]], None, "raise")),
]


@pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="NumPy oracle")
@pytest.mark.parametrize(("name", "args"), BAD)
def test_random_state_errors_are_numpys(name, args):
    import numpy as np

    with pytest.raises(ValueError) as want:
        getattr(np.random.RandomState(0), name)(*args)
    with pytest.raises(ValueError) as got:
        getattr(rnd.RandomState(0), name)(*args)
    assert str(got.value) == str(want.value)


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
    "standard_gamma32": ("standard_gamma", (0.3,), {"dtype": "float32"}),
    "standard_gamma32_3": ("standard_gamma", (3.0,), {"dtype": "float32"}),
    "standard_exponential_inv": ("standard_exponential", (), {"method": "inv"}),
    "standard_exponential_inv32": ("standard_exponential", (), {"method": "inv", "dtype": "float32"}),
    "triangular_wide": ("triangular", (0.1, 1.3, 3.7), {}), "binomial_large": ("binomial", (10**6, 0.37), {}),
    "poisson_large": ("poisson", (1e6,), {}), "zipf_heavy": ("zipf", (1.1,), {}), "zipf_light": ("zipf", (2000.0,), {}),
    "negative_binomial_one": ("negative_binomial", (5, 1.0), {}), "integers_one": ("integers", (3, 4), {}),
    "integers_u64": ("integers", (0, 2**64), {"dtype": "uint64"}),
    "multivariate_hypergeometric_count": ("multivariate_hypergeometric", ([5, 10, 15, 20], 30), {"method": "count"}),
    "dirichlet_zeros": ("dirichlet", ([0.0, 0.05, 0.0, 0.02],), {}),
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
    for bits in ("PCG64", "MT19937"):
        for seed in (0, 7, 12345):
            ours, numpy = (m.Generator(getattr(m, bits)(seed)) for m in (rnd, np.random))
            got, want = (getattr(g, name)(*args, size=40, **kw) for g in (ours, numpy))
            assert got.tolist() == want.tolist() and got.dtype.name == want.dtype.name
            # The same number of draws, and the same 32-bit half left over.
            assert ours.random(dtype="float32") == numpy.random(dtype="float32") and ours.bytes(3) == numpy.bytes(3)
