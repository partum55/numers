"""Bugs found by the review of the files with the most `unsafe`."""

import os
import subprocess
import sys

import numers as nm
import numpy as np
import pytest

# Twice the elements of one thread's piece and more, so that the walk would be split.
N = 1_000_000


def overlapping(lib):
    """A writeable view whose neighbouring rows share an element, and the memory behind it."""
    x = lib.zeros(N + 1, dtype="int64")
    return x, lib.lib.stride_tricks.as_strided(x, shape=(N, 2), strides=(8, 8))


def test_an_overlapping_output_is_written_as_numpy_writes_it():
    results = []
    for lib in (np, nm):
        x, v = overlapping(lib)
        lib.add(lib.arange(2 * N, dtype="int64").reshape(N, 2), 0, out=v)
        results.append(np.array(x.tolist()))
    np.testing.assert_array_equal(*results)


def test_an_overlapping_output_of_take_is_written_as_numpy_writes_it():
    results = []
    for lib in (np, nm):
        x, v = overlapping(lib)
        a = lib.arange(2 * N, dtype="int64").reshape(N, 2)
        lib.take(a, lib.arange(N), axis=0, out=v)
        results.append(np.array(x.tolist()))
    np.testing.assert_array_equal(*results)


RACE = """
import os, threading, time, numers as nm
big, small, rhs = nm.ones((1100, 1100)), nm.eye(300), nm.ones(300)
big @ big
nm.linalg.solve(small, rhs)
before = len(os.listdir("/proc/self/task"))
stop = False
def solve():
    while not stop:
        nm.linalg.solve(small, rhs)
other = threading.Thread(target=solve)
other.start()
for _ in range(20):
    big @ big
stop = True
other.join()
# Before Python 3.13, `join` returns while the thread is still leaving. A pool's threads never leave.
for _ in range(100):
    if len(os.listdir("/proc/self/task")) <= before:
        break
    time.sleep(0.01)
print(len(os.listdir("/proc/self/task")) - before)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts threads in /proc")
def test_linear_algebra_on_two_threads_starts_no_second_pool():
    env = dict(os.environ, NUMERS_NUM_THREADS="4")
    out = subprocess.run([sys.executable, "-c", RACE], env=env, capture_output=True, text=True, check=True)
    assert int(out.stdout) <= 0


class Interface:
    def __init__(self, data, shape=(3,), **more):
        self.__array_interface__ = {
            "version": 3,
            "data": data,
            "shape": shape,
            "typestr": "|u1",
            **more,
        }


@pytest.mark.parametrize("data", [b"abc", bytearray(b"abc"), memoryview(b"abc")])
def test_array_interface_with_a_buffer_as_data(data):
    assert nm.asarray(Interface(data)).tolist() == [97, 98, 99]


def test_array_interface_data_offset_and_strides():
    got = nm.asarray(Interface(b"abcdef", offset=1, strides=(2,)))
    assert got.tolist() == [98, 100, 102]


def test_array_interface_shares_a_writable_buffer():
    data = bytearray(b"abc")
    got = nm.asarray(Interface(data))
    got[0] = 122
    assert data == b"zbc"


@pytest.mark.parametrize("more", [{"offset": 1}, {"offset": -1}, {"strides": (2,)}, {"strides": (-1,)}])
def test_array_interface_that_leaves_its_buffer(more):
    with pytest.raises(ValueError):
        nm.asarray(Interface(b"abc", **more))


def test_array_interface_without_data_on_an_object_that_is_no_buffer():
    class Nothing:
        __array_interface__ = {"version": 3, "typestr": "|u1", "shape": (2,)}  # noqa: RUF012

    with pytest.raises(ValueError, match="data"):
        nm.asarray(Nothing())


def packed():
    """A record array of NumPy and its field `b`, whose elements are not aligned."""
    rec = np.zeros(4, dtype=[("a", "u1"), ("b", "<i4")])
    return rec, rec["b"]


@pytest.mark.parametrize(
    "write",
    [
        lambda b: nm.add.at(b, [0], 5),
        lambda b: nm.asarray(b).__iadd__(7),
        lambda b: nm.add(nm.arange(4, dtype="int32"), 1, out=b),
        lambda b: nm.copyto(b, 3),
    ],
    ids=["at", "iadd", "out", "copyto"],
)
def test_a_write_to_unaligned_memory_is_never_lost_in_silence(write):
    rec, b = packed()
    try:
        write(b)
    except (ValueError, TypeError):
        return
    assert rec["b"].any()


def test_copies_of_unaligned_memory_stay_writable():
    rec, b = packed()
    for got in (nm.array(b), nm.asarray(b, dtype="int64"), nm.sort(b), nm.asarray(b).copy()):
        got += 1
        assert got.tolist() == [1, 1, 1, 1]
    assert not rec["b"].any()


@pytest.mark.parametrize("name", ["mean", "std", "var"])
def test_a_reduction_of_an_empty_array_warns(name):
    with pytest.warns(RuntimeWarning, match="invalid value"):
        assert np.isnan(getattr(nm.asarray([]), name)())
