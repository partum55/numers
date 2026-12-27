"""numers-pyo3, through the extension module crates/numers-pyo3-test.

Build it first: `maturin develop -m crates/numers-pyo3-test/Cargo.toml`.
"""

import gc

import numers as nr
import numpy as np
import pytest

ext = pytest.importorskip("numers_pyo3_test")

DTYPES = [
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
]


def layouts(dtype):
    a = nr.arange(12).reshape(3, 4).astype(dtype)
    yield "contiguous", a
    yield "strided", a[:, ::2]
    yield "reversed", a[::-1, ::-1]
    yield "transposed", a.T
    yield "zero-d", nr.array(1, dtype=dtype)
    yield "empty", nr.empty((0, 3), dtype=dtype)


def same(got, want):
    assert type(got) is nr.ndarray
    assert (got.dtype, got.shape) == (want.dtype, want.shape)
    assert got.tolist() == want.tolist()


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_dtype_and_layout(dtype):
    for name, a in layouts(dtype):
        same(ext.echo(a), a)
        same(ext.copy(a), a)
        if a.size:
            assert ext.address(a) == a.ctypes.data, name


@pytest.mark.parametrize("dtype", DTYPES)
def test_echo_shares_memory_and_copy_does_not(dtype):
    a = nr.arange(6).astype(dtype)
    assert nr.shares_memory(ext.echo(a), a)
    assert not nr.shares_memory(ext.copy(a), a)


def test_an_argument_is_read_only_and_a_fresh_result_is_not():
    a = nr.arange(3.0)
    assert not ext.echo(a).flags.writeable
    out = ext.copy(a)
    out[0] = 5.0
    assert out.tolist() == [5.0, 1.0, 2.0] and a.tolist() == [0.0, 1.0, 2.0]


def test_a_read_only_argument():
    a = nr.arange(3.0)
    a.flags.writeable = False
    same(ext.add(a, a), a * 2)


def test_a_read_only_result_stays_so():
    memory = bytes(24)
    out = ext.echo(nr.frombuffer(memory))
    assert nr.shares_memory(out, nr.frombuffer(memory)) and out.base is not None
    with pytest.raises(ValueError):
        out.flags.writeable = True


def test_misaligned_elements_are_copied():
    # The field after a one-byte field of a packed record of NumPy is at odd addresses.
    record = np.zeros(3, dtype=[("flag", "u1"), ("x", "f8")])
    record["x"] = [1.0, 2.0, 3.0]
    a = nr.asarray(record["x"])
    assert ext.address(a) % 8 == 0
    same(ext.add(a, a), nr.array([2.0, 4.0, 6.0]))


def test_results_outlive_the_arguments():
    a = nr.arange(1000.0)
    echoed, summed = ext.echo(a), ext.add(a, a)
    del a
    gc.collect()
    assert echoed.sum() == 499500.0 and summed.sum() == 999000.0


def test_an_array_that_rust_keeps_is_copied():
    holder = ext.Holder(3)
    a = holder.get()
    a[0] = 7.0
    assert holder.values() == [0.0, 0.0, 0.0]


def test_many_axes_and_subclasses():
    deep = nr.arange(4.0).reshape((1,) * 9 + (4,))
    same(ext.add(deep, deep), deep * 2)
    masked = nr.ma.masked_array([1.0, 2.0], [False, True])
    assert ext.echo(masked).tolist() == nr.asarray(masked).tolist()
    same(ext.add(np.arange(3.0), nr.arange(3.0)), nr.arange(3.0) * 2)


def test_an_argument_pins_its_memory():
    a = nr.arange(3.0)
    out = ext.echo(a)
    with pytest.raises(ValueError):
        a.resize(100)
    del out
    a.resize(5)
    assert a.tolist() == [0.0, 1.0, 2.0, 0.0, 0.0]


def test_a_result_is_an_array_like_any_other():
    out = ext.copy(nr.arange(3.0))
    out.resize(5)
    assert out.tolist() == [0.0, 1.0, 2.0, 0.0, 0.0]
    view = ext.copy(nr.arange(4.0))[::2]
    gc.collect()
    assert view.tolist() == [0.0, 2.0]


def test_the_field_of_a_record():
    a = nr.zeros(3, dtype=[("flag", "u1"), ("x", "f8")])
    a["x"] = [1.0, 2.0, 3.0]
    same(ext.add(a["x"], 1), nr.array([2.0, 3.0, 4.0]))


def test_what_asarray_takes():
    same(ext.add([1, 2], 3), nr.array([4, 5]))
    with pytest.raises(TypeError, match="unsupported dtype"):
        ext.echo(nr.array(["a"]))


def test_errors_are_the_ones_of_numers():
    with pytest.raises(nr.linalg.LinAlgError, match="Singular matrix"):
        ext.solve(nr.zeros((2, 2)), nr.ones(2))
    with pytest.raises(ValueError, match="broadcast"):
        ext.add(nr.ones(2), nr.ones(3))


def test_errstate():
    one, zero = nr.ones(1), nr.zeros(1)
    with pytest.warns(RuntimeWarning, match="divide by zero encountered in divide"):
        ext.divide(one, zero)
    with nr.errstate(divide="raise"), pytest.raises(FloatingPointError):
        ext.divide(one, zero)
    with nr.errstate(all="ignore"):
        assert ext.divide(one, zero).tolist() == [float("inf")]
    seen = []
    old = nr.seterrcall(lambda kind, flag: seen.append(kind))
    try:
        with nr.errstate(divide="call"):
            ext.divide(one, zero)
    finally:
        nr.seterrcall(old)
    assert seen == ["divide by zero"]
