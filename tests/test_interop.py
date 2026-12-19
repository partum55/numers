"""Interop with NumPy (an explicit interop test: needs NumPy)."""

import pytest

np = pytest.importorskip("numpy")

import numers as nr


def test_dlpack_versioned_is_writeable_and_readonly_flag():
    a = nr.arange(4.0)
    x = np.from_dlpack(a)
    assert x.flags.writeable and x.tolist() == [0.0, 1.0, 2.0, 3.0]
    x[0] = 9
    assert a[0] == 9.0
    r = nr.arange(3.0)
    r.setflags(write=False)
    y = np.from_dlpack(r)
    assert not y.flags.writeable and y.tolist() == [0.0, 1.0, 2.0]
    with pytest.raises(BufferError):
        r.__dlpack__()  # legacy capsules cannot say read-only


def test_array_interface_offset_ignored_for_address():
    base = np.arange(6, dtype="int32")

    class Iface:
        __array_interface__ = {**base.__array_interface__, "offset": 8}  # noqa: RUF012

    assert nr.asarray(Iface()).tolist() == list(range(6))


def test_array_namespace():
    assert nr.arange(2).__array_namespace__() is nr


def test_numpy_functions_on_numers_arrays():
    a = nr.arange(6.0).reshape(2, 3)
    assert np.sum(a) == 15.0 and np.asarray(a).shape == (2, 3)
