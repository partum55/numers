"""NumPy's ``numpy.lib.format``: the part numers has, ``open_memmap``."""

from .. import _numers as _n


def open_memmap(filename, mode="r+", dtype=None, shape=None, fortran_order=False, version=None, *,
                max_header_size=10000):
    """Opens a ``.npy`` file as a memory map, or creates one with ``mode="w+"``.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.open_memmap.html
    """
    return _n._open_memmap(filename, mode, dtype, shape, fortran_order, version)
