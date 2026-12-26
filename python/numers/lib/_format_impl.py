"""NumPy's ``numpy.lib.format``: the part numers has, ``open_memmap``."""

from .. import _numers as _n


def open_memmap(filename, mode="r+", dtype=None, shape=None, fortran_order=False, version=None, *,
                max_header_size=10000):
    """Opens a ``.npy`` file as a memory map, or creates one with ``mode="w+"``.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.open_memmap.html
    """
    from . import format as _format
    if hasattr(filename, "read") or hasattr(filename, "write"):
        raise ValueError("Filename must be a string or a path-like object.  Memmap cannot use existing file handles.")
    if "w" not in mode:
        with open(filename, "rb") as f:
            _format._check_length(f.read(12), max_header_size)
    elif version is None:
        shape = shape if isinstance(shape, tuple) else (shape,)
        version = tuple(_n._npy_header(_n.dtype(dtype), fortran_order, shape, None)[6:8])
        if version[0] > 1:
            import warnings
            warnings.warn(f"Stored array in format {version[0]}.0. It can only be read by NumPy >= "
                          f"{'1.9' if version[0] == 2 else '1.17'}", UserWarning, stacklevel=2)
    return _n._open_memmap(filename, mode, dtype, shape, fortran_order, version)
