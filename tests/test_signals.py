"""Warnings and the floating-point error state, against NumPy."""

import asyncio
import contextvars
import re
import warnings

import numers as nr
import numpy as np
import pytest


def raised(mod, source):
    """What ``source`` warns and raises when ``np`` is ``mod``."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            exec(source, {"np": mod})
            error = None
        except Exception as e:
            error = (type(e).__name__, str(e))
    # The same message may come once per operand or once per call; NumPy's count differs there.
    # An object in a message has its own address in each run.
    return sorted({(x.category.__name__, re.sub(" at 0x[0-9a-f]+", "", str(x.message))) for x in w}), error


CASES = [
    # casts that lose a value
    "np.array([70000]).astype('e')",
    "np.array([1e300]).astype('f4')",
    "np.array([2e300j]).astype('c8')",
    "np.array([np.inf]).astype('i4')",
    "np.array([np.nan]).astype('u1')",
    "np.array([1e10]).astype('i2')",
    "np.array([1e10]).astype('i8')",
    "np.array([1e19]).astype('u8')",
    "a = np.zeros(3, 'f4'); a[0] = 1e300",
    "a = np.zeros(3, 'e'); a[0] = '70000'",
    "a = np.zeros(3, 'e'); a.fill(70000)",
    "a = np.zeros(3, 'u1'); a[0] = np.float64(np.inf)",
    "a = np.zeros(3, 'f4'); a[[True, False, True]] = np.array([1e300, 1.])",
    "a = np.zeros(3, 'i4'); a[[0, 1]] = np.array([np.nan, 1.])",
    "a = np.zeros(3, 'i4'); a.flat[:] = np.array([np.nan, 1., 2.])",
    "np.copyto(np.zeros(3, 'f4'), 1e300, casting='unsafe')",
    "np.copyto(np.zeros(2, 'i4'), np.array([np.nan, 1.]), casting='unsafe', where=[True, False])",
    "np.copyto(np.zeros(2, 'i4'), np.array([np.nan, 1.]), casting='unsafe', where=[False, True])",
    "np.float16(70000)",
    "np.float32(1) + 3e100",
    "np.array([1, 1e-40], 'f4')",
    "np.float32(1) * 1e-50",
    "a = np.zeros(1, 'f4'); a[0] = 1e-50",
    "np.float32(np.float64(1e-50))",
    "np.complex64(3) + complex(2**300)",
    # complex to real
    "np.array([1j]).astype('f8')",
    "np.array([1j]).astype('?')",
    "a = np.zeros(2); a[:] = np.array([1j, 2])",
    "np.copyto(np.zeros(1), np.array([1j]), casting='unsafe')",
    # integer overflow of scalars, and not of arrays
    "np.int8(127) + np.int8(1)",
    "np.int8(-128) - np.int8(1)",
    "np.int64(2**62) * np.int64(4)",
    "np.uint64(2**63) * np.uint64(2**63)",
    "np.uint8(100) + 200",
    "-np.int8(-128)",
    "abs(np.int16(-32768))",
    "-np.uint8(8)",
    "-np.uint8(0)",
    "np.int32(-2**31) * np.int32(-1)",
    "np.int8(-128) // np.int8(-1)",
    "divmod(np.int8(1), np.int8(0))",
    "np.array(127, 'i1') + np.array(1, 'i1')",
    "np.array([127], 'i1') + np.int8(1)",
    "np.add(np.int8(127), np.int8(1))",
    # same_value
    "np.array([1.0, 2.0]).astype('i1', casting='same_value')",
    "np.array([1.5]).astype(int, casting='same_value')",
    "np.array([1.1]).astype('f4', casting='same_value')",
    "np.array([np.nan]).astype('f4', casting='same_value')",
    "np.array([np.nan]).astype('i8', casting='same_value')",
    "np.array([2**53 + 1]).astype('f8', casting='same_value')",
    "np.array([-1]).astype('u1', casting='same_value')",
    "np.array([2**63], 'u8').astype('i8', casting='same_value')",
    "np.array([2]).astype('?', casting='same_value')",
    "np.array([1 + 0j]).astype('f8', casting='same_value')",
    "np.array([1 + 1j]).astype('f8', casting='same_value')",
    "np.can_cast('f8', 'i4', 'same_value')",
    "np.add([1], [2], casting='same_value')",
    # floating-point errors
    "np.fmod(np.array([1.], 'e'), np.array([0.], 'e'))",
    "np.sin(np.array([np.inf], 'e'))",
    "np.add.accumulate(np.array([np.inf, -np.inf]))",
    "np.dot(np.array([1e200]), np.array([1e200]))",
    "divmod(np.float64(1e300), np.float64(1e-300))",
    "np.array([1], 'm8[s]') % np.array([0], 'm8[s]')",
    # deprecations
    "np.timedelta64(3)",
    "np.timedelta64('NaT')",
    "np.datetime64('NaT')",
    "np.add(np.timedelta64(3, 's'), 5)",
    "np.maximum(np.ones(1), np.zeros(1), np.empty(1))",
    "np.tri(3.0)",
    "r = np.triu_indices(n=np.float64(3.5), k=0.5)\nassert r[0].size == 6",
    "r = np.tril_indices(4, -1.5)\nassert r[0].size == 6",
    "np.histogram([True, True, False])",
    "np.dtype('(3)3S,')",
    "assert np.dtype('3S,') == np.dtype([('f0', 'S3')])",
    "assert np.linalg.qr(np.eye(2), mode='economic').shape == (2, 2)",
    "a, b = np.timedelta64('NaT', 's'), np.timedelta64('NaT', 's'); assert hash(a) != hash(b)",
    "hash(np.timedelta64(1))",
    "np.rec.array([(1, 'a')], names='x, shape').shape = ['b']",
    "np.fix(1.5)",
    "np.dtype('(2)i,')",
    "np.dtype('f8', align=3)",
    "np.linalg.qr(np.eye(2), mode='full')",
    "np.partition(np.arange(4), 2.0)",
    # empty input
    "import io\nnp.loadtxt(io.BytesIO(b''))",
    "import io\nnp.loadtxt(io.BytesIO(b'1 2'), skiprows=2, unpack=True, ndmin=2)",
    # user warnings
    "np.nanmin(np.array([np.nan]))",
    "np.nanmax(np.array([[np.nan, 1.]]), axis=0)",
    "np.nanmean([np.nan])",
    "np.nanvar([np.nan])",
    # casts made through dtype=, out= and casting="unsafe"
    "np.sum(np.array([1+1j]), dtype='f8')",
    "np.mean(np.array([1+1j]), dtype='f8')",
    "np.add.reduce(np.array([1+1j]), dtype='f8')",
    "np.cumsum(np.array([1+1j]), dtype='f8')",
    "np.var(np.array([1+1j]), dtype='f8')",
    "np.nansum(np.array([1+1j]), dtype='f8')",
    "np.stack([np.array([1+1j])], dtype='f8', casting='unsafe')",
    "np.concatenate([np.array([1+1j])], dtype='f8', casting='unsafe')",
    "np.concatenate([np.array([1e300])], dtype='f4')",
    "np.stack([np.array([1e300])], dtype='f4')",
    "np.linspace(0, 1e300, 2, dtype='f4')",
    "np.array(['1e300']).astype('f4')",
    "np.linspace(0, 1e300, 2, dtype='e')",
    "np.logspace(0, 300, 2, dtype='f4')",
    "assert np.linspace(0, 1, 3, dtype='f2').tolist() == [0, 0.5, 1]",
    "np.sum(np.array([1e300]), dtype='f4')",
    "assert np.full(2, 1j, dtype='f8').tolist() == [0, 0]",
    "assert np.full(2, np.nan, dtype='i4').shape == (2,)",
    "np.full_like(np.zeros(2), 1j)",
    "a = np.zeros(1, 'f4'); a += np.array([1e300])",
    "np.add(np.array([1e300]), 0, out=np.zeros(1, 'f4'))",
    "np.add(np.array([np.nan]), 0, out=np.zeros(1, 'i4'), casting='unsafe')",
    "np.add(np.array([1e300]), 0, out=np.zeros(1, 'f4'), where=np.array([True]))",
    "np.add(np.array([1e300]), 0, out=np.zeros(1, 'f4'), where=np.array([False]))",
    "np.add.reduce(np.array([1e300]), out=np.zeros((), 'f4'))",
    "np.sqrt(np.array([1e300]), out=np.zeros(1, 'e'))",
    "np.copyto(np.zeros(2, 'f4'), np.array([1e300, 1.]), where=[False, True])",
    "a = np.zeros((300, 300), 'f4'); a[1:] = np.full((299, 300), 1e300)",
    # matrix products
    "np.matmul(np.array([[60000]], 'f2'), np.array([[60000]], 'f2'))",
    "np.dot(np.array([60000], 'f2'), np.array([60000], 'f2'))",
    "np.matmul(np.array([[1e200]]), np.eye(1), out=np.zeros((1, 1), 'f4'))",
    "np.vecdot([1e308], [10.])",
    "np.outer([1e308], [10.])",
    "np.kron([1e308], [10.])",
    "np.inner([1e308], [10.])",
    "np.tensordot([1e308], [10.], 1)",
    "np.dot(2., np.array([1e308]))",
    "np.dot(np.array([1e308, np.nan]), np.array([10., 1]))",
    "np.matmul(np.full((200, 200), 1e200), np.full((200, 200), 1e200))",
    "np.matmul(np.full((200, 200), np.nan), np.eye(200))",
    "np.matmul(np.full((2, 2), np.nan + 0j), np.eye(2))",
    "np.einsum('i,i', np.array([1e308]), np.array([10.]))",
    "np.einsum('i->', np.array([1e308, 1e308]))",
    "np.vdot(np.array([1e308]), np.array([10.]))",
    # reductions and accumulations
    "np.cumsum(np.array([1e308, 1e308]))",
    "np.cumprod(np.array([1e308, 10.]))",
    "np.cumsum(np.array([np.inf, -np.inf]))",
    "np.nancumsum(np.array([1e308, 1e308]))",
    "np.cumsum(np.array([np.nan, 1.]))",
    "np.var([1e308, -1e308])",
    "np.std([1e200, -1e200])",
    "np.var([np.nan, 1.])",
    "np.linalg.norm([1e200, 1e200])",
    "np.linalg.norm([np.nan, 1.])",
    "np.nanmean([np.inf, -np.inf])",
    "np.nansum([np.inf, -np.inf])",
    "np.nanprod([1e308, 10.])",
    "np.nanvar([1e308, -1e308])",
    "np.nansum([np.nan, 1.])",
    "np.nanmean([[np.nan, 1.], [2., np.nan]], axis=0)",
    "np.nanstd([np.nan, 1., 2.])",
    "np.sum(np.array([1e308, 1e308]))",
    "np.round(np.array([1e308]), 2)",
    "np.round(np.array([np.nan, 1.25]), 1)",
    "np.trapezoid([1e308, 1e308])",
    "np.trapezoid([np.nan, 1.])",
    # rot90 and the triangles with floats or huge integers
    "assert np.rot90(np.eye(2), 2**70).tolist() == np.eye(2).tolist()",
    "np.rot90(np.eye(2), np.nan)",
    "np.rot90(np.eye(2), np.inf)",
    "assert np.tril(np.ones((2, 2)), 0.5).sum() == 4",
    "assert np.triu(np.ones((2, 2)), 1.5).sum() == 0",
    # datetime parsing
    "np.datetime64('x' * 200)",
    "np.array([b'\\xffbad']).astype('M8[us]')",
]

TRIANGLES = [
    "np.tri(3, k=0.5)",
    "np.tri(3, 2.5, k=-0.5)",
    "np.tri(2.5, k=1.7)",
    "np.tri(3, k=-1.7)",
    "np.tri(3, k=1e300)",
    "np.tri(3, k=-1e300)",
    "np.tri(3, k=np.nan)",
    "np.tri(np.nan)",
    "np.tri(-np.inf)",
    "np.tri(3, k=2**70)",
    "np.tri(-2**70)",
    "np.triu_indices(3, 1.5)",
    "np.triu_indices(3, 0.5)",
    "np.tril_indices(3, 0.5)",
    "np.tril_indices(3, -0.5)",
    "np.triu_indices(2**70)",
    "np.triu_indices(2**62)",
    "np.tril_indices(2**70)",
    "np.triu_indices(3, 2**70)",
    "np.triu_indices(3, np.nan)",
    "np.triu_indices_from(np.eye(3), 1.5)",
    "np.tril_indices_from(np.eye(3), 0.5)",
    "np.tril(np.ones((2, 2)), np.nan)",
    "np.tril(np.ones(3), 0.5)",
    "np.tril(np.ones((2, 2)), 2**70)",
]


def made(mod, source):
    """The values ``source`` gives, or the kind of its error."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = eval(source, {"np": mod})
    except Exception as e:
        return type(e).__name__
    return [(a.shape, a.tolist()) for a in (r if isinstance(r, tuple) else [r])]


@pytest.mark.parametrize("source", TRIANGLES)
def test_triangles_like_numpy(source):
    assert made(nr, source) == made(np, source)


@pytest.mark.parametrize("shape", [(), (7,)])
def test_one_state_for_every_function(shape):
    # median and cov look at the context's state, not at the thread's.
    ctx = contextvars.copy_context()
    ctx.run(nr.seterr, all="ignore")
    with pytest.warns(RuntimeWarning, match="invalid value"):
        nr.median(nr.zeros((0, *shape)), axis=0)
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        nr.cov([[1.0]])


def test_ignore_all_still_names_empty_slices():
    with nr.errstate(all="ignore"), pytest.warns(RuntimeWarning, match="Mean of empty slice"):
        nr.nanmean(nr.full(100_000, nr.nan))


def test_large_casts_report_from_every_thread():
    a = nr.zeros(10**6)
    a[-1] = 1e300
    f = nr.zeros(10**6, "f4")
    for source in ("a.astype('f4')", "f[:] = a", "np.copyto(f, a)", "np.array(a, 'f4')"):
        with pytest.warns(RuntimeWarning, match="overflow encountered in cast"):
            exec(source, {"np": nr, "a": a, "f": f})


@pytest.mark.parametrize("source", CASES)
def test_warnings_like_numpy(source):
    assert raised(nr, source) == raised(np, source)


@pytest.mark.parametrize("source", [c for c in CASES if "astype" in c or "+" in c or "dot" in c or "1e-" in c])
def test_errstate_raise_like_numpy(source):
    source = "with np.errstate(all='raise'):\n    " + source.replace("; ", "\n    ")
    assert raised(nr, source) == raised(np, source)


class Log:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)


@pytest.mark.parametrize("mode", ["log", "call"])
def test_log_and_call(mode):
    got = []
    for mod in (np, nr):
        log = Log()
        calls = []
        sink = log if mode == "log" else lambda kind, flag: calls.append((kind, flag))
        with mod.errstate(all=mode, call=sink):
            mod.array([1.0, 0.0]) / mod.array([0.0, 0.0])
        got.append((log.lines, calls))
        assert mod.geterr()["divide"] == "warn"
    assert got[0] == got[1]


def test_errstate_enter_once():
    state = nr.errstate(invalid="ignore")
    with state:
        pass
    with pytest.raises(TypeError, match="Cannot enter"), state:
        pass


def test_errstate_is_local_to_a_task():
    async def hold(mode):
        with nr.errstate(invalid=mode):
            await asyncio.sleep(0.01)
            return nr.geterr()["invalid"]

    async def main():
        return await asyncio.gather(hold("raise"), hold("print"), hold("ignore"))

    assert asyncio.run(main()) == ["raise", "print", "ignore"]


def test_ignored_cast_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with nr.errstate(all="ignore"):
            nr.array([1e300, np.nan]).astype("f4")
