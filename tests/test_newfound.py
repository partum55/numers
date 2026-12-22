"""Gaps that NumPy's tests of lib, nditer, memmap, random and polynomial found, compared with NumPy."""

import collections.abc
import gzip
import hashlib
import importlib
import io
import warnings

import numers as nm
import numpy as np
import pytest


def outcome(lib, code, **names):
    """What ``code`` gives with ``lib`` as ``np``: the value, dtype and warnings, or the type of the error."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = eval(code, {"np": lib, "io": io, **names})
        except Exception as e:
            return "raises", next(c.__name__ for c in type(e).__mro__ if c.__module__ == "builtins")
    messages = [str(w.message) for w in caught if "generic" not in str(w.message)]
    return plain(value), messages


def plain(x):
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    if hasattr(x, "dtype"):
        return str(x.dtype).replace("numers.", ""), getattr(x, "shape", ()), repr(x.tolist() if x.ndim else x.item())
    return repr(x)


def same(code, **names):
    assert outcome(nm, code, **names) == outcome(np, code, **names)


@pytest.mark.parametrize("code", [
    "np.loadtxt(['ab cd', 'e f'], dtype=str)",
    "np.loadtxt(['ab,cd'], dtype='U1', delimiter=',')",
    "np.loadtxt(['ab é'], dtype=bytes)",
    "np.loadtxt(['2012-03', '2013-01-15'], dtype='M8')",
    "np.loadtxt(['1 2'], dtype='m8[s]')",
    "np.loadtxt(['ab c'], dtype='U4', converters=lambda s: s.upper())",
    "np.loadtxt(['1,2'], dtype='i8,U3', delimiter=',', converters={1: lambda s: s * 3})",
    "np.loadtxt(['(7+-5j) 1+-2j'], dtype=complex)",
    "np.loadtxt(['1,2,3'], delimiter=',', comments=',')",
    "np.loadtxt(['1,2,3'], delimiter=',', comments=['#', ','])",
    "np.loadtxt(['1 2'], comments=' ')",
    "np.loadtxt(['1 2'], delimiter='\\n')",
    "np.loadtxt(['1 2', '3'])",
    "np.loadtxt('no.such.file', ndmin=3)",
    "np.loadtxt('no.such.file', ndmin=None)",
    "np.loadtxt('no.such.file', skiprows=-1)",
    "np.loadtxt('no.such.file', max_rows=1.0)",
    "np.loadtxt(io.BytesIO('1 2'.encode('utf-16')), encoding='utf-16')",
    "np.genfromtxt(['1 2', '3 4', 'x'], skip_footer=1)",
    "np.genfromtxt(['a b'], dtype=str)",
    "np.genfromtxt(['1,2', '3,4'], delimiter=b',', unpack=True)",
    "np.genfromtxt(io.BytesIO(b'name age\\nann 4'), dtype=None, names=True, encoding='bytes')",
    "np.loadtxt(['1 2'], delimiter='')",
    "np.loadtxt([], ndmin=2).shape",
    "np.loadtxt(['1 2'], comments='')",
])
def test_reading_text(code):
    same(code)


def test_universal_newlines(tmp_path):
    (tmp_path / "old.txt").write_bytes(b"1 2\r3 4\r\n5 6\r")
    same("np.loadtxt(path)", path=tmp_path / "old.txt")


def test_compressed_text(tmp_path):
    for lib in (np, nm):
        lib.savetxt(tmp_path / f"{lib.__name__}.gz", lib.array([["a", "bc"], ["d", "e"]]), fmt="%s")
    ours, theirs = (gzip.decompress((tmp_path / f"{n}.gz").read_bytes()) for n in ("numers", "numpy"))
    assert ours == theirs
    same("np.loadtxt(path, dtype=str)", path=tmp_path / "numpy.gz")


@pytest.mark.parametrize("encoding", [None, "utf-16"])
@pytest.mark.parametrize("make", [io.BytesIO, io.StringIO])
def test_saved_text_encoding(make, encoding):
    written = []
    for lib in (np, nm):
        out = make()
        lib.savetxt(out, lib.array(["é"]), fmt="%s", encoding=encoding, header="Ā" if make is io.StringIO else "")
        written.append(out.getvalue())
    assert written[0] == written[1]


def test_saving_bad_format():
    same("np.savetxt(io.BytesIO(), [1], fmt=99)")


@pytest.mark.parametrize("unit", ["s", "D"])
@pytest.mark.parametrize("code", [
    "np.full((2, 2), np.nan, dtype=m)",
    "np.full_like(np.zeros(2, m), np.nan)",
    "np.median(np.array([[1, 4], [-1, -4], [5, 2]], m), axis=1)",
    "np.median(np.array([1, 'NaT', 3], m))",
    "np.nanmedian(np.array([1, 'NaT', 4], m))",
    "np.nanmedian(np.full((3, 3), np.nan, m), axis=0)",
    "np.percentile(np.array([10, 40, 20], m), 50)",
    "np.quantile(np.array([0, 40, 80], m), [0, .25, 1])",
    "np.nanmin(np.array([[1, 'NaT'], ['NaT', 'NaT']], m), axis=1)",
    "np.nanmax(np.array([1, 'NaT', 3], m))",
    "np.nanargmin(np.array([1, 'NaT', 3], m))",
    "np.nansum(np.array([1, 2], m))",
    "np.nanmean(np.array([2, 4], m))",
    "np.diff(np.array([1, 4, 9], m), n=2)",
    "np.diff(np.array([1, 4, 9], m.replace('m', 'M')))",
    "np.percentile(np.array([10, 40], m.replace('m', 'M')), 50)",
])
def test_times(code, unit):
    same(code, m=f"m8[{unit}]")


@pytest.mark.parametrize("code", [
    "np.histogram([.5, 1.5], weights=np.array([2, 3]))",
    "np.histogram([.5, 1.5], bins=2, weights=np.array([1+2j, 3j]))",
    "np.histogram([.5, 1.5], weights=np.ones(2, 'f4'))",
    "np.histogram([.5, 1.5], weights=np.ones(2), density=True)",
    "np.histogram([1, 2, 3], 'auto', weights=[1, 2, 3])",
    "np.histogram(np.tile(np.arange(9), 100), 'auto')",
    "np.histogramdd([[], []], bins=([0, 1], [0, 1]))[0]",
    "np.histogramdd([[], [], []], bins=2)[0]",
    "np.histogramdd([1.0], bins=[[0., .5, 1.]])[0]",
    "np.histogramdd(np.arange(8).reshape(2, 4), bins=[-1, 2, 4, 5])",
    "np.histogramdd(np.arange(8).reshape(2, 4), bins=[1, .99, 1, 1])",
    "np.histogramdd(np.arange(8).reshape(2, 4), bins=[1, 1])",
    "np.ediff1d(np.array([1, 2], 'i2'), to_begin=65536, to_end=65540)",
    "np.ediff1d([1, 2], to_end=np.nan)",
    "np.histogramdd(np.arange(6).reshape(3, 2), bins=[3, [-np.inf, 2, 10]])[0]",
    "np.ones(3, 'V')",
    "np.broadcast_to(np.zeros((1, 3, 1)), (3, 2))",
    "np.broadcast_arrays(np.zeros(3), np.zeros((2, 3)))[1].flags.writeable",
    "np.float32(np.arange(3))",
    "np.real(1 + 2j), np.imag(1 + 2j)",
    "np.unpackbits(np.zeros(2, 'u1'), count=-17)",
    "np.random.RandomState(1).multinomial(10, 0.3)",
])
def test_functions(code):
    same(code)


@pytest.mark.parametrize("code", [
    "np.nanmin(np.full((2, 2), np.nan), axis=1)",
    "np.nanmax(np.full(3, np.nan))",
    "np.nanmean(np.full(3, np.nan))",
    "np.nanvar(np.full(3, np.nan))",
    "np.nanmedian(np.full((3, 3), np.nan), axis=1)",
    "np.nanargmin(np.array([]))",
    "np.nanargmin(np.full(3, np.nan))",
    "np.interp([], [], [])",
    "np.empty((0, 3)).view(np.uint32).shape",
    "np.random.default_rng(1).standard_normal(out=np.empty((6, 2))[::3])",
    "(lambda a: np.diff(a, n=0) is a)([1, 2])",
    "np.shares_memory(np.zeros(3), np.zeros(3), max_work=None)",
    "np.may_share_memory(np.zeros(3), np.zeros(3), max_work=None)",
    "np.add.accumulate([1, 2], axis=None)",
    "np.add.reduceat([1, 2], [0], axis=None)",
    "np.arange(3).astype(float, 'K', 'unsafe', False).tolist()",
])
def test_edges(code):
    same(code)


@pytest.mark.parametrize("code", [
    "np.random.default_rng(1).integers([-2**63], [2**63], endpoint=False)",
    "np.random.default_rng(1).integers([0, 0], [2**64], dtype=np.uint64)",
    "np.random.default_rng(1).integers([-2**63 - 1], 0)",
    "np.random.default_rng(1).integers(0, [2**64 + 1], dtype=np.uint64)",
    "np.random.RandomState(1).randint([-2**63 - 1], 0, dtype=np.int64)",
    "type(np.random.default_rng(1).integers(0, 9, dtype=bool)).__name__",
    "np.random.default_rng(1).integers(0, 9, dtype=np.int16).dtype",
    "np.random.default_rng(1).shuffle(np.array(3))",
    "np.random.default_rng(1).permutation(1.2)",
    "np.random.default_rng(1).multivariate_hypergeometric([], 0)",
    "np.random.default_rng(1).multivariate_hypergeometric([1.5, 2], 1)",
    "np.random.default_rng(1).choice(3, p=np.array([1, 2, 3], 'f2') / 6)",
    "len(np.random.default_rng(1).__reduce__())",
    "len(np.random.PCG64(1).__getstate__())",
])
def test_random(code):
    same(code)


@pytest.mark.parametrize("make", ["default_rng", "RandomState"])
def test_shuffle_strings(make):
    same(f"(lambda a: (np.random.{make}(3).shuffle(a), a)[1])(np.array(['a', 'bb', 'c' * 40, 'd']))")


@pytest.mark.parametrize("dtype", ["int16", "float64"])
def test_where_mask_on_the_memory_of_the_output(dtype):
    def negate(lib):
        v = lib.arange(1, 9, dtype=dtype)
        mask = lib.frombuffer(memoryview(v), dtype=bool)[::v.itemsize]  # the same memory, imported
        lib.negative(v[::-1], out=v, where=mask)
        return v.tolist()

    assert negate(nm) == negate(np)


def test_hashing_a_matrix_of_bytes():
    same("__import__('hashlib').sha256(np.arange(6, dtype=np.int8).reshape(2, 3)).hexdigest()")
    assert hashlib.sha256(nm.arange(6, dtype=nm.int8).reshape(2, 3)).hexdigest()


def test_match_takes_arrays_apart(tmp_path):
    for a in (nm.arange(3), nm.memmap(tmp_path / "m", "i4", "w+", shape=3)):
        match a:
            case [x, *_]:
                assert x == a[0]
            case _:
                raise AssertionError(type(a))
        assert not isinstance(a, collections.abc.Sequence)


def test_npz_file(tmp_path):
    for lib in (np, nm):
        lib.savez(tmp_path / "a.npz", *[lib.arange(2)] * 6)
    ours, theirs = nm.load(tmp_path / "a.npz"), np.load(tmp_path / "a.npz")
    assert repr(ours) == repr(theirs)
    assert sorted(dir(ours.f)) == sorted(dir(theirs.f))
    assert ours.f.arr_1.tolist() == theirs.f.arr_1.tolist()


def test_the_harness_swaps_submodules():
    suite = importlib.import_module("tests.numpy_suite")
    assert suite.swap("import numpy.polynomial.chebyshev as cheb\n") == \
        "import _numers_shim.polynomial.chebyshev as cheb\n"
    assert suite.swap("import numpy._core.umath as um\n") == "import numpy._core.umath as um\n"


@pytest.mark.parametrize("code", [
    "np.percentile(np.array([0, 10], 'm8[s]'), 55)",
    "np.percentile(np.array([-3, 4, 11, 100], 'M8[D]'), 50)",
    "np.median(np.array([0, 10**16 + 1, 10**16 + 3], 'm8[ns]'))",
    "np.percentile(np.array([0, 10**16 + 1, 10**16 + 3], 'm8[ns]'), 100)",
    ("np.percentile(np.array(['1700-01-01T00:00:00.000000001', '2000-01-01T00:00:00.000000001', '2200-01-01'],"
     " 'M8[ns]'), 50)"),
    "np.median(np.array([-3, -2], 'm8[s]'))",
    "np.median(np.array([2**62, 2**62 + 2], 'm8[s]'))",
    "np.nanpercentile(np.array([[1, 'NaT', 4], ['NaT', 'NaT', 'NaT']], 'M8[s]'), [30, 70], axis=1)",
    "np.percentile(np.array([1, 'NaT'], 'm8[s]'), 50)",
    "np.nanargmin(np.array([5, 'NaT', 1], 'm8[s]'))",
    "np.nanargmax(np.array([[5, 'NaT', 1]], 'M8[s]'))",
    "np.nanargmax(np.array([[5, 'NaT', 1]], 'M8[s]'), keepdims=True)",
    "np.nancumsum(np.array([5, 'NaT', 1], 'm8[s]'))",
    "np.diff(np.array([1, 2, 4], 'm8[s]'), prepend=np.array(0, 'm8[s]'))",
    "np.diff(np.array([1, 2, 4], 'm8[s]'), append=9)",
    "np.diff(np.array([1, 2, 4], 'M8[s]'), prepend=np.array(0, 'M8[s]'), append=np.array([9], 'M8[s]'))",
])
def test_times_exactly(code):
    same(code)


@pytest.mark.parametrize("method", [
    "linear", "midpoint", "weibull", "hazen", "median_unbiased", "normal_unbiased", "interpolated_inverted_cdf",
    "lower", "higher", "nearest", "inverted_cdf", "averaged_inverted_cdf", "closest_observation",
])
def test_percentiles_of_times_as_numpy_rounds_them(method):
    rng = np.random.default_rng(0)
    for size, span in [(2, 30), (5, 1000), (8, 10**17)]:
        values = rng.integers(-span, span, size).tolist()
        for unit in ("m8[s]", "M8[ns]"):
            same(f"np.percentile(np.array({values}, {unit!r}), np.arange(0, 101, 3), method={method!r}).astype('i8')")


@pytest.mark.parametrize("code", [
    "np.random.default_rng(0).binomial([2**64 + 5, 1], 1.0)",
    "np.random.default_rng(0).binomial(2**64, .5)",
    "np.random.default_rng(0).multinomial([2**64 + 3, 1], [.5, .5])",
    "np.random.default_rng(0).hypergeometric([2**64, 1], 1, 1)",
    "np.random.RandomState(0).binomial([2**64 + 5, 1], 1.0)",
    "np.random.default_rng(0).uniform([0, 1], [2**64, 5])",
    "np.random.default_rng(0).normal([2**64, 0], 1)",
    "np.random.default_rng(0).choice(2, p=['0.5', '0.5'])",
    "np.random.default_rng(0).choice(3, p=[__import__('fractions').Fraction(1, 3)] * 3)",
    "np.random.default_rng(0).choice(3, p=[None] * 3)",
    "np.random.RandomState(0).choice(3, p=[None] * 3)",
    "np.random.RandomState(0).choice(2, p=['0.5', '0.5'])",
    "np.random.default_rng(3).permuted(np.array(['a', 'bb', 'c', 'd']))",
    "np.random.default_rng(3).permuted(np.array([['a', 'b', 'c'], ['d', 'e', 'f']]), axis=1)",
    "np.random.default_rng(3).permuted(np.array([[1, 2, 3], [4, 5, 6]], 'm8[s]'), axis=0)",
    "np.random.default_rng(3).permuted(np.array([(1, 'a'), (2, 'b'), (3, 'c')], 'i4,U1'))",
])
def test_random_arguments(code):
    same(code)


def test_nan_probabilities_message():
    with pytest.raises(ValueError, match="Probabilities contain NaN"):
        nm.random.default_rng(0).choice(3, p=[None] * 3)


@pytest.mark.parametrize("code", [
    "np.histogram([1, 2, 2, 3], bins=3, weights=np.array([1 + 1j, 1, 3, 1 + 2j]), density=True)",
    "np.histogram([1, 2, 2, 3], bins=3, weights=np.ones(4, 'c16'), density=True)",
    "np.histogram2d([1, 2], [1, 2, 3])",
    "np.loadtxt(['1::2'], delimiter='::')",
    "np.loadtxt(['é'.encode('cp1252')], dtype=str, encoding='cp1252')",
    "np.genfromtxt(['1 2', '3 4'], dtype=None, unpack=True)",
    "np.float64(np.array([1, 2, 3]))",
    "np.complex128(np.array([1, 2]))",
    "np.bool_(np.array([1, 0]))",
    "np.float64([1, 2])",
    "np.int32([[1], [2]])",
    "np.int8([300])",
    "np.int8(np.array([300]))",
    "np.iscomplexobj(type('Duck', (), {'dtype': np.dtype(complex)})())",
    "np.isrealobj(type('Duck', (), {'dtype': np.dtype(complex)})())",
])
def test_review_findings(code):
    same(code)


@pytest.mark.parametrize("name, values, message", [
    ("nanmean", [60000, 60000], "overflow encountered in nanmean"),
    ("nanvar", [60000, 60000], "overflow encountered in nanvar"),
    ("nanmean", [float("inf"), float("-inf")], "invalid value encountered in nanmean"),
])
def test_nan_functions_keep_the_words_of_other_events(name, values, message):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(nm, name)(nm.array(values, "f2"))
    assert [str(w.message) for w in caught] == [message]
    with nm.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("error")
        getattr(nm, name)(nm.array(values, "f2"))


def test_variance_about_a_mean_without_degrees_of_freedom():
    with pytest.warns(RuntimeWarning, match="Degrees of freedom"):
        assert nm.var(nm.arange(3.0), mean=1.0, ddof=9) == nm.inf


@pytest.mark.parametrize("encoding", ["UTF_8", "L1", "cp1252"])
def test_encoding_aliases(tmp_path, encoding):
    (tmp_path / "t.txt").write_bytes("é x".encode(encoding))
    same("np.loadtxt(path, dtype=str, encoding=encoding)", path=tmp_path / "t.txt", encoding=encoding)


@pytest.mark.parametrize("code", [
    "np.var(a, mean=np.array(2.0))",
    "np.std(a, axis=1, mean=np.zeros((2, 1)), ddof=1)",
    "np.var(a.astype(int), mean=2, keepdims=True)",
    "np.var(a * 1j, mean=1j)",
    "np.nanvar(b, axis=1, mean=np.nanmean(b, axis=1, keepdims=True))",
    "np.nanstd(b, mean=1.5, correction=1)",
    "np.nanvar(b.astype('f4'), axis=0, mean=0.1, where=b > 0)",
    "np.nanstd(b, axis=1, mean=0.0, ddof=2)",
    "np.nanvar(a.astype(int), mean=1)",
    "np.nanstd(b, dtype=int, mean=0.0)",
])
def test_spread_about_a_given_mean(code):
    a = "np.arange(6.0).reshape(2, 3)"
    b = "np.array([[1, np.nan, 2], [np.nan, np.nan, 5.5]])"
    same(f"(lambda a, b: {code})({a}, {b})")
