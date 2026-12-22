"""Nothing a caller passes may kill Python: not a huge size, not a spec that holds itself, not a wide format.

Each kind runs in its own process, as a failure here can be an abort or a segfault, and each case runs with
NumPy and with numers, which must raise the same kind of exception (or none at all, both).
"""

import io
import json
import subprocess
import sys
import textwrap

import numers as nm
import numpy as np
import pytest

# `M` elements are past the address space, `B` of them past what an array can count.
PRELUDE = """
import io, json, sys
M, B = 2**48, 2**62

def big(n=B):
    return np.broadcast_to(np.uint8(1), (n,))

def deep(n, wrap, x):
    for _ in range(n):
        x = wrap(x)
    return x

def myself():
    l = []
    l.append(l)
    return l

def field_of_myself():
    l = []
    l.append(("f", l))
    return l

def format_of_myself():
    d = {"names": ["a"], "formats": [None]}
    d["formats"][0] = d
    return d

class Described:
    @property
    def subdtype(self):
        return (self, (1,))

def npy(descr):
    header = "{'descr': " + descr + ", 'fortran_order': False, 'shape': (1,), }\\n"
    return io.BytesIO(b"\\x93NUMPY\\x02\\x00" + len(header).to_bytes(4, "little") + header.encode())
"""

# Every case raises what NumPy raises, unless a pair says what numers raises instead. NumPy's string
# functions report a length past memory as a dtype it does not understand.
KINDS = {
    "creation": [
        "np.zeros(M)",
        "np.empty(M)",
        "np.ones(M)",
        "np.full(M, 7)",
        "np.full(M, 'a')",
        "np.zeros(M, dtype='i4,f8')",
        "np.zeros(M, dtype='M8[s]')",
        "np.zeros_like(big())",
        "np.full_like(np.uint8(1), 1, shape=M)",
        ("np.zeros(2**63)", "ValueError"),
        ("np.zeros((2**62, 0))", "ValueError"),
        ("np.zeros((0, 2**62, 2**62))", "ValueError"),
        "np.eye(2**31)",
        "np.ndarray((2**63,), buffer=bytes(8), strides=(0,), dtype='i1')",
        "np.ndarray((2**60,), buffer=bytes(8), strides=(0,))",
        ("np.arange(M)", "MemoryError"),
        "np.linspace(0, 1, M)",
        "np.logspace(0, 1, M)",
        "np.geomspace(1, 2, M)",
        "np.linspace(0, 1, B)",
        "np.hanning(M)",
        "np.kaiser(M, 1.0)",
        "np.diag_indices(B)",
        "np.diag_indices(1, B)",
        "np.tril_indices(4, k=B, m=B)",
        "np.triu_indices(B)",
        "np.diag(big(2**31))",
        "np.vander([1, 2], N=M)",
        "np.arange(np.datetime64('2020-01-01'), M)",
        "np.fft.fftfreq(M)",
        "np.polynomial.chebyshev.chebpts2(M)",
    ],
    "copies": [
        "np.array(big())",
        "np.array([big()])",
        "np.array([big(), big()], dtype=float)",
        "np.array(range(B))",
        "np.copy(big())",
        "big().copy('F')",
        "big().flatten()",
        "big().tobytes()",
        "big().tolist()",
        "np.asarray(big(), dtype='f4')",
        ("big().astype('S8')", "ValueError"),
        "big() + 1",
        "-big()",
        "np.add.outer(big(2**31), big(2**31))",
        "np.sort(big())",
        "np.unique(big())",
        ("np.cumsum(big())", "MemoryError"),
        "np.flatnonzero(big())",
        "np.max(big().reshape(2, -1), axis=0)",
        "np.ma.zeros(M)",
        "int(next(iter(big(M))))",
        "list(big(M))",
        "np.concatenate(big())",
        ("np.column_stack(big())", "MemoryError"),
        "np.digitize(big(M), big(M))",
        "np.ediff1d(big(M), big(M))",
        "np.asarray([big(M)])",
        ("np.testing.assert_array_max_ulp(np.broadcast_to(1.0, (M,)), np.broadcast_to(1.0, (M,)))", "AssertionError"),
        ("big(M) == 'a'", "MemoryError"),
        ("np.unstack(big(M))", "MemoryError"),
    ],
    "sequences": [
        ("np.zeros(range(M))", "MemoryError"),
        ("np.zeros(range(2**64))", "OverflowError"),
        ("np.broadcast_to(np.arange(3), range(M))", "MemoryError"),
        ("np.arange(3).reshape(big(M))", "MemoryError"),
        ("np.arange(3).transpose(big(M))", "MemoryError"),
        ("np.arange(3).item(big(M))", "MemoryError"),
        ("np.sum(np.arange(3), axis=range(M))", "MemoryError"),
        "np.add.reduce(np.arange(3), range(M))",
        ("np.abs.reduce(big(M), big(M))", "TypeError"),
        ("np.partition(np.arange(3), range(M))", "MemoryError"),
        ("np.arange(3).repeat(range(M))", "MemoryError"),
        ("np.roll([1], range(M))", "MemoryError"),
        ("np.indices(range(M))", "MemoryError"),
        ("np.fft.fftn(np.eye(2), s=range(M))", "MemoryError"),
    ],
    "shapes": [
        "np.repeat(1, M)",
        "np.tile(1, M)",
        "np.pad([1], M)",
        "np.resize(1, M)",
        "a = np.arange(3); a.resize(M, refcheck=False)",
        "np.concatenate([np.zeros((0, 2**61), 'u1')] * 4, axis=1)",
        "np.roll(big(), 1)",
        ("np.append(big(), 1)", "MemoryError"),
        "np.unpackbits(np.uint8([1]), count=M)",
        "np.bincount([M])",
        "np.zeros(3)[big(M)]",
        "np.take(np.zeros(3), big(M))",
        ("np.array_split(np.zeros(3), M)", "MemoryError"),
        "np.kron(big(2**31), big(2**31))",
        ("np.outer(big(2**31), big(2**31))", "MemoryError"),
        "np.tensordot(big(2**31), big(2**31), 0)",
        "np.intersect1d(big(M), [1])",
        "np.median(big(M))",
        "np.percentile(big(M), 50)",
        "np.select([np.broadcast_to(True, (M,))], [1])",
        "np.choose(big(M), [1, 2])",
        "np.polyint([1, 2], 2**48)",
        "np.bincount([1], minlength=B)",
        "np.histogram([1, 2], bins=M)",
        "np.dot(np.zeros((2**24, 1)), np.zeros((1, 2**24)))",
        "np.fft.fft([1.0], n=M)",
    ],
    "strings": [
        ("np.strings.ljust(np.array(['a']), M)", "MemoryError"),
        "np.strings.str_len(np.broadcast_to(np.array('a'), (M,)))",
        "np.strings.equal(np.broadcast_to(np.array('a'), (M,)), 'a')",
        "np.strings.add(np.broadcast_to(np.array('a'), (M,)), 'a')",
        "np.char.upper(np.broadcast_to(np.array('a'), (M,)))",
        "np.strings.partition(np.broadcast_to(np.array('a'), (M,)), 'a')",
        "np.datetime_as_string(np.broadcast_to(np.datetime64('2020-01-01'), (M,)))",
        ("np.strings.center(np.array(['a'] * 1000), 2**28)", "MemoryError"),
        ("np.strings.zfill(np.array([b'1']), B)", "ValueError"),
        ("np.strings.multiply(np.array(['a']), M)", "MemoryError"),
        ("np.strings.expandtabs(np.array(['\\t']), 2**31 - 1)", "OverflowError"),
        ("np.strings.replace(np.array(['a' * 100000]), 'a', 'b' * 100000)", "OverflowError"),
        "np.base_repr(5, padding=M)",
        "np.binary_repr(5, width=M)",
    ],
    "random": [
        "np.random.random(M)",
        "np.random.rand(2**31, 2**31)",
        "np.random.randn(M)",
        "np.random.randint(0, 5, size=M)",
        "np.random.normal(size=M)",
        "np.random.poisson(size=M)",
        "np.random.choice(5, size=M)",
        "np.random.choice(M, size=3, replace=False)",
        "np.random.permutation(M)",
        "np.random.multinomial(1, [.5, .5], size=M)",
        "np.random.dirichlet([1, 1], size=M)",
        "np.random.bytes(M)",
        "np.random.default_rng(1).random(M)",
        "np.random.default_rng(1).integers(5, size=M)",
        "np.random.default_rng(1).permutation(M)",
        "np.random.PCG64(1).random_raw(M)",
        "np.random.SeedSequence(1).generate_state(M)",
    ],
    "recursion": [
        "np.dtype(field_of_myself())",
        "np.zeros(1, dtype=field_of_myself())",
        "np.dtype(format_of_myself())",
        "d = {}; d['a'] = (d, 0); np.dtype(d)",
        "np.dtype(deep(100000, lambda t: (t, 1), 'f8'))",
        "np.dtype(deep(100000, lambda t: [('a', t)], 'f8'))",
        ("np.dtype(Described())", "RecursionError"),
        ("t = deep(1000, lambda t: np.dtype([('a', t)]), np.dtype('f8')); repr(t)", "RecursionError"),
        "np.block(myself())",
        ("a = np.arange(3); a[:] = deep(100000, lambda x: [x], 1)", "ValueError"),
        "np.array(deep(100000, lambda x: [x], 1))",
        ("""np.load(npy("[('a', '<f8', (%d,))]" % B))""", "ValueError"),
        ("""np.load(npy("[('a'," * 100000 + "'f8'" + ")]" * 100000), max_header_size=10**7)""", "ValueError"),
    ],
    "formats": [
        "np.format_float_positional(np.float64(1.5), precision=100000, unique=False)",
        "np.format_float_positional(np.float32(1.5), precision=2**31 - 1, unique=False)",
        "np.format_float_positional(1.5, pad_left=100000)",
        "np.format_float_positional(1.5, pad_right=100000)",
        "np.format_float_positional(1.5, precision=100000)",
        "np.format_float_scientific(1.5, exp_digits=100000)",
        "np.format_float_scientific(1.5, pad_left=100000)",
        "np.array2string(np.array([1.5]), precision=100000, floatmode='fixed')",
        "np.savetxt(io.StringIO(), [1.5], fmt='%.100000f')",
        "np.strings.mod(np.array(['%.100000e']), 1.5)",
        "np.binary_repr(-5, width=100000)",
        "np.frombuffer(b'12345678', dtype='f8', count=B)",
        "np.zeros((0, 2**48), dtype='u1').T.tolist()",
        "np.roll([1, 2, 3], -2**63)",
        "np.roll(np.eye(2), B, axis=(0, 0, 0, 0))",
        "np.arange(3)[::-2**63]",
        "np.arange(3)[B::B]",
    ],
}

# NumPy loops over these for years instead of allocating, so only numers is run.
ENDLESS = [
    "np.all(big(M))",
    "np.any(big(M))",
    "np.max(big(M))",
    "np.min(big(M))",
    "np.maximum.reduce(big(M))",
    "np.max(np.broadcast_to(np.uint8(1), (2, M // 2)), axis=1)",
    "np.ma.array(big(M)).max()",
    "np.add.at(np.arange(3.0), big(M), 1)",
    "np.busday_count([big(M)], np.arange(3))",
]

# NumPy itself takes all memory on these under Python 3.14, so only numers is run.
NUMPY_TAKES_ALL = [
    "np.column_stack(big())",
    "np.unstack(big(M))",
    "np.broadcast_to(np.arange(3), range(M))",
    "np.indices(range(M))",
    "np.outer(big(2**31), big(2**31))",
]

RUN = """
import numpy, numers
KINDS = (MemoryError, RecursionError, OverflowError, ValueError, TypeError, RuntimeError)
out = []
cases, numers_only = json.loads(sys.stdin.read())
for case in cases:
    raised = []
    for module in (numpy, numers):
        if module is numpy and case in numers_only:
            raised.append(None)
            continue
        try:
            globals()["np"] = module
            exec(case, dict(globals()))
            raised.append(None)
        except BaseException as e:
            raised.append(next((k.__name__ for k in KINDS if isinstance(e, k)), type(e).__name__))
    out.append(raised)
    print(case, raised, file=sys.stderr, flush=True)
print(json.dumps(out))
"""


def run(code, stdin=""):
    r = subprocess.run([sys.executable, "-c", code], input=stdin, capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, f"exit {r.returncode}, last: {r.stderr[-600:]}"
    return r.stdout


@pytest.mark.parametrize("kind", KINDS)
def test_raises_and_does_not_crash(kind):
    cases = [c if isinstance(c, tuple) else (c, None) for c in KINDS[kind]]
    got = json.loads(run(PRELUDE + RUN, json.dumps([[c for c, _ in cases], NUMPY_TAKES_ALL])).splitlines()[-1])
    wrong = {
        case: {"numpy": numpy, "numers": numers}
        for (case, instead), (numpy, numers) in zip(cases, got)
        if numers != (instead or numpy)
    }
    assert not wrong


def test_reductions_of_views_past_memory_raise():
    code = """
    for case in json.loads(sys.stdin.read()):
        print(case, file=sys.stderr, flush=True)
        try:
            exec(case)
        except MemoryError:
            continue
        sys.exit(f"{case}: no MemoryError")
    """
    run(PRELUDE + "import numers as np\n" + textwrap.dedent(code), json.dumps(ENDLESS))


def test_iteration_is_lazy():
    a = nm.arange(3)
    it = iter(a)
    assert next(it) == 0
    a[1] = 7
    assert [int(x) for x in it] == [7, 2]
    assert [r.tolist() for r in nm.eye(2)] == [[1.0, 0.0], [0.0, 1.0]]


def test_views_past_memory_still_work():
    code = """
    import numers as np
    a = np.broadcast_to(np.uint8(1), (2**62,))
    print(a.shape[0], int(a[-1]), a[:3].tolist())
    assert np.triu_indices(2**62, m=0)[0].size == 0
    """
    assert run(textwrap.dedent(code)).split() == [str(2**62), "1", "[1,", "1,", "1]"]
    # NumPy itself runs out of memory and dies here, so there is nothing to compare with.
    run("""
import io, numers as np
try:
    np.save(io.BytesIO(), np.broadcast_to(np.uint8(1), (2**62,)))
except MemoryError:
    pass
""")


@pytest.mark.parametrize(
    "call",
    [
        lambda np: np.format_float_positional(1.5, precision=1000, unique=False),
        lambda np: np.format_float_positional(np.float32(0.1), precision=16000, unique=False),
        lambda np: np.format_float_positional(1.5, precision=100000),
        lambda np: np.format_float_positional(1.5, min_digits=100000),
        lambda np: np.binary_repr(-5, width=100000),
        lambda np: np.strings.mod(np.array(["%.70000f", "%.70000e", "%.70000g"]), 1 / 3).tolist(),
        lambda np: np.dtype(_nested(np, 100)).itemsize,
        lambda np: repr(np.zeros(2, _nested(np, 20))),
        lambda np: np.roll([1, 2, 3], -(2**63)).tolist(),
        lambda np: np.arange(3)[:: -(2**63)].tolist(),
        lambda np: np.ndarray((2**60 - 1,), buffer=bytes(8), strides=(0,)).shape,
    ],
)
def test_large_but_possible_still_works(call):
    assert call(nm) == call(np)


def _nested(np, n):
    d = np.dtype("f8")
    for _ in range(n):
        d = np.dtype([("a", d)])
    return d


def test_savetxt_wide_format_matches():
    def text(module):
        out = io.StringIO()
        module.savetxt(out, [1.5, -2.25e300], fmt=["%.70000f"])
        return out.getvalue()

    assert text(nm) == text(np)
