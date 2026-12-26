"""Parameters that take Python functions (vectorize, text converters), and quoted text, compared with NumPy."""

import io
import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")


def same(call):
    def run(xp):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                return call(xp)
            except Exception as e:
                return e
    ours, theirs = run(nr), run(np)
    if isinstance(theirs, Exception):
        assert (type(ours), str(ours)) == (type(theirs), str(theirs))
        return
    for a, b in zip(*[r if isinstance(r, tuple) else (r,) for r in (ours, theirs)], strict=True):
        assert (str(a.dtype), a.shape, a.tolist()) == (str(b.dtype), b.shape, b.tolist())


@pytest.mark.parametrize("call", [
    lambda xp: xp.vectorize(lambda x: x + 1)([1, 2, 3]),
    lambda xp: xp.vectorize(lambda x: x + 1)(xp.array([1, 2], "f4")),
    lambda xp: xp.vectorize(lambda x: x + 1)(3),
    lambda xp: xp.vectorize(lambda x: x + 1)([]),
    lambda xp: xp.vectorize(lambda x: x + 1, otypes="d")([]),
    lambda xp: xp.vectorize(lambda x: x, otypes="z"),
    lambda xp: xp.vectorize(lambda x: x, otypes=3),
    lambda xp: xp.vectorize(lambda x: (x, x * 2.0))([1, 2]),
    lambda xp: xp.vectorize(lambda x: x * 1.5, otypes=[int])([1, 2]),
    lambda xp: xp.vectorize(lambda x, y=2: x * y)([1, 2], y=[[3], [4]]),
    lambda xp: xp.vectorize(lambda x, p: sum(p) * x, excluded=[1])([1, 2], [3, 4, 5]),
    lambda xp: xp.vectorize(lambda x, p: sum(p) * x, excluded=["p"])([1, 2], p=[3, 4, 5]),
    lambda xp: xp.vectorize(otypes=[float])(lambda x: x)([1, 2]),
])
def test_vectorize(call):
    same(call)


@pytest.mark.parametrize("call", [
    lambda xp: xp.vectorize(lambda a: a.sum(), signature="(n)->()")(xp.arange(6).reshape(2, 3)),
    lambda xp: xp.vectorize(lambda a: a[::-1], signature=" ( n ) -> (n)")(xp.arange(6).reshape(2, 3)),
    lambda xp: xp.vectorize(lambda a, b: a @ b, signature="(m,n),(n)->(m)")(xp.arange(24).reshape(2, 3, 4), [1, 2, 3, 4]),
    lambda xp: xp.vectorize(lambda a, b: a @ b, signature="(m,n),(n)->(m)")(xp.arange(24).reshape(2, 3, 4), [1, 2, 3]),
    lambda xp: xp.vectorize(lambda a: a, signature="(m,n)->(m)")([1, 2, 3]),
    lambda xp: xp.vectorize(lambda a: (a.sum(), a), signature="(n)->(),(n)")(xp.arange(6).reshape(2, 3)),
    lambda xp: xp.vectorize(lambda a: (a.sum(), a), signature="(n)->()")(xp.arange(6).reshape(2, 3)),
    lambda xp: xp.vectorize(lambda a: xp.array([a, a, a]), signature="()->(n)")([1, 2]),
    lambda xp: xp.vectorize(lambda a: a, signature="(n)->(n)")(xp.zeros((0, 3))),
    lambda xp: xp.vectorize(lambda a: a, signature="(n)->(m)", otypes="f")(xp.zeros((0, 3))),
    lambda xp: xp.vectorize(lambda a: a, signature="(n)->(n)", otypes="f")(xp.zeros((0, 3))),
    lambda xp: xp.vectorize(lambda a: a, signature="(n->(n)"),
    lambda xp: xp.vectorize(lambda a: a, signature="(n)->(n)")(1, 2),
])
def test_vectorize_signature(call):
    same(call)


def test_vectorize_cache_calls_once_per_element():
    for cache, n in ((False, 4), (True, 3)):
        calls = []
        assert nr.vectorize(lambda x: calls.append(x) or x, cache=cache)([1, 2, 3]).tolist() == [1, 2, 3]
        assert len(calls) == n


def test_vectorize_is_a_decorator():
    @nr.vectorize
    def f(x):
        "doc"
        return x

    @nr.vectorize(otypes=[float], signature="(n)->()")
    def total(a):
        return a.sum()

    assert (f.__name__, f.__doc__, total.__name__) == ("f", "doc", "total") and total([[1, 2], [3, 4]]).tolist() == [3, 7]


def load(text, name="loadtxt", **kwargs):
    return lambda xp: getattr(xp, name)(io.StringIO(text), **kwargs)


@pytest.mark.parametrize("call", [
    load('"1","2"\n"3",4', delimiter=",", quotechar='"'),
    load('"1\n","2"\n"3",4', delimiter=",", quotechar='"'),
    load('1,"2', delimiter=",", quotechar='"'),
    load('"1" "2"\n\n"3"  4 # "x\n', quotechar='"', max_rows=1),
    load('"1"2,"""3"', delimiter=",", quotechar='"', converters=len),
    load('1,""\n', delimiter=",", quotechar='"', converters=lambda s: float(s or -1)),
    load('# c\n"1",2\n"3",4\n"5",6', delimiter=",", quotechar='"', skiprows=2, max_rows=1),
    load('x\r\n"1",2\r\n"3",4\r\n', delimiter=",", quotechar='"', skiprows=1, usecols=[-1]),
    load("1,2", delimiter=",", quotechar="''"),
    load("1,2", delimiter=",", quotechar=""),
    load("1,2", delimiter=",", quotechar=3),
    load("1,2", delimiter=",", comments="123", quotechar='"'),
    load("1,2", delimiter=",", comments=["#", "%"], quotechar='"'),
    load("1,2", delimiter=",", quotechar=","),
    load("1 2", quotechar="#"),
    load("1 2", quotechar=" "),
    load("1 2", quotechar="\n"),
])
def test_quotechar(call):
    same(call)


def test_quotes_keep_comments_and_delimiters():
    seen = []
    nr.loadtxt(io.StringIO('"a,#b" \n"c ""d"""'), delimiter=" ", quotechar='"', usecols=[0], converters=lambda s: seen.append(s) or 0)
    assert seen == ["a,#b", 'c "d"']


@pytest.mark.parametrize("call", [
    load("1, 2", delimiter=",", converters=lambda s: s.count(" ")),
    load("1,2", delimiter=",", converters={0: lambda s: float(s) * 10}),
    load("1,2", delimiter=",", converters={-1: lambda s: float(s) * 10}),
    load("1,2", delimiter=",", converters={5: float}),
    load("1,2", delimiter=",", converters={-3: float}),
    load("1,2,3", delimiter=",", converters={2: lambda s: 9}, usecols=[0, 2]),
    load("1,2,3", delimiter=",", converters={-1: lambda s: 9}, usecols=[0, 2]),
    load("1,2,3", delimiter=",", converters={1: lambda s: 9}, usecols=[0, 2]),
    load("0,1,2\n0,1,2,3,4", delimiter=",", usecols=[0, -1], converters={-1: lambda x: -1}),
    load("1,2", delimiter=",", converters={0: 3}),
    load("1,2", delimiter=",", converters={"a": float}),
    load("1,2", delimiter=",", converters=3),
    load("1,x", delimiter=",", converters=lambda s: "3"),
    load("1,x", delimiter=",", converters=lambda s: 1.7, dtype=int),
    load("1,2", delimiter=",", converters=lambda s: len(s + b"a"), encoding="bytes"),
    load("1 2\n3 4", converters=lambda s: float(s) + 1, unpack=True, dtype="f4"),
    load("", converters=float),
])
def test_loadtxt_converters(call):
    same(call)


def test_failing_converter():
    def fail(s):
        raise KeyError(s)
    with pytest.raises(ValueError, match="could not convert") as e:
        nr.loadtxt(io.StringIO("1 2"), converters={1: fail})
    assert isinstance(e.value.__cause__, KeyError)
    with pytest.raises(KeyError):
        nr.genfromtxt(io.StringIO("1 2"), converters={1: fail})


@pytest.mark.parametrize("call", [
    load("1,2", "genfromtxt", delimiter=",", converters={0: lambda s: float(s) * 10}),
    load("1,2", "genfromtxt", delimiter=",", converters={-1: lambda s: float(s) * 10}),
    load("1,x\n3,", "genfromtxt", delimiter=",", converters={1: lambda s: float(s) + 1}, filling_values=-9.0),
    load("1,2", "genfromtxt", delimiter=",", converters={1: lambda s: int(s)}, dtype=int),
    load("1,2,3", "genfromtxt", delimiter=",", converters={2: lambda s: 9.0}, usecols=[0, 2]),
    load("1,2", "genfromtxt", delimiter=",", converters={1: lambda s: 1 / 0}),
    load("1,2", "genfromtxt", delimiter=",", converters=float),
    load("1 2\n3 4", "genfromtxt", converters={0: lambda s: float(s) + 0.5}, missing_values="3"),
])
def test_genfromtxt_converters(call):
    same(call)


def test_genfromtxt_converter_of_another_type():
    """The columns differ then, so both make records."""
    got, want = (m.genfromtxt(io.StringIO("1,2"), delimiter=",", converters={0: lambda s: 9}) for m in (nr, np))
    assert (str(got.dtype), got.tolist()) == (str(want.dtype), want.tolist())
