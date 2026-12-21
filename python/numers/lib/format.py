"""``numpy.lib.format``: the ``.npy`` format, whose headers and data the Rust core reads and writes."""

import io as _io
import math as _math
import os as _os
import warnings as _warnings

from .. import _numers as _n

__all__ = [
    "ARRAY_ALIGN",
    "BUFFER_SIZE",
    "EXPECTED_KEYS",
    "GROWTH_AXIS_MAX_DIGITS",
    "MAGIC_LEN",
    "MAGIC_PREFIX",
    "descr_to_dtype",
    "drop_metadata",
    "dtype_to_descr",
    "header_data_from_array_1_0",
    "isfileobj",
    "magic",
    "open_memmap",
    "read_array",
    "read_array_header_1_0",
    "read_array_header_2_0",
    "read_magic",
    "write_array",
    "write_array_header_1_0",
    "write_array_header_2_0",
]

EXPECTED_KEYS = {"descr", "fortran_order", "shape"}
MAGIC_PREFIX = b"\x93NUMPY"
MAGIC_LEN = len(MAGIC_PREFIX) + 2
ARRAY_ALIGN = 64
BUFFER_SIZE = 2**18
GROWTH_AXIS_MAX_DIGITS = 21
_MAX_HEADER_SIZE = 10000


def _check_version(version):
    if version not in ((1, 0), (2, 0), (3, 0), None):
        raise ValueError(f"we only support format version (1,0), (2,0), and (3,0), not {version}")


def _read_bytes(fp, size, what):
    data = bytearray()
    while len(data) < size:
        part = fp.read(size - len(data))
        if not part:
            raise ValueError(f"EOF: reading {what}, expected {size} bytes got {len(data)}")
        data += part
    return bytes(data)


def magic(major, minor):
    """The magic string of a version of the format.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.magic.html"""
    if not 0 <= major <= 255:
        raise ValueError("major version must be 0 <= major < 256")
    if not 0 <= minor <= 255:
        raise ValueError("minor version must be 0 <= minor < 256")
    return MAGIC_PREFIX + bytes([major, minor])


def read_magic(fp):
    """Reads the magic string; the version ``(major, minor)`` of the format.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.read_magic.html"""
    text = _read_bytes(fp, MAGIC_LEN, "magic string")
    if text[:-2] != MAGIC_PREFIX:
        raise ValueError(f"the magic string is not correct; expected {MAGIC_PREFIX!r}, got {text[:-2]!r}")
    return text[-2], text[-1]


def drop_metadata(dtype, /):
    """``dtype`` without its metadata: itself if it has none.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.drop_metadata.html"""
    return dtype if dtype.metadata is None else _n.empty(0, dtype).dtype


def dtype_to_descr(dtype):
    """What the header says of ``dtype``: its ``str``, or the list of its fields.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.dtype_to_descr.html"""
    if dtype.metadata is not None:
        _warnings.warn("metadata on a dtype is not saved to an npy/npz. Use another format (such as pickle) to "
                       "store it.", UserWarning, stacklevel=2)
    return dtype.str if dtype.names is None else dtype.descr


def descr_to_dtype(descr):
    """The dtype that ``dtype_to_descr`` described.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.descr_to_dtype.html"""
    if isinstance(descr, (str, _n.dtype)):
        return _n.dtype(descr)
    if isinstance(descr, tuple):
        return _n.dtype((descr_to_dtype(descr[0]), descr[1]))
    return _n._parse_npy_descr(repr(descr))


def header_data_from_array_1_0(array):
    """The dict of the header for ``array``.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.header_data_from_array_1_0.html"""
    flags = array.flags
    return {"shape": array.shape, "fortran_order": flags.f_contiguous and not flags.c_contiguous,
            "descr": dtype_to_descr(array.dtype)}


def _write_header(fp, d, version):
    header = _n._npy_header(descr_to_dtype(d["descr"]), d["fortran_order"], d["shape"], version)
    if version is None and header[6] > 1:
        _warnings.warn(f"Stored array in format {header[6]}.0. It can only be read by NumPy >= "
                       f"{'1.9' if header[6] == 2 else '1.17'}", UserWarning, stacklevel=3)
    fp.write(header)


def write_array_header_1_0(fp, d):
    """Writes the header ``d`` in format 1.0.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.write_array_header_1_0.html"""
    _write_header(fp, d, (1, 0))


def write_array_header_2_0(fp, d):
    """Writes the header ``d`` in format 2.0.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.write_array_header_2_0.html"""
    _write_header(fp, d, (2, 0))


def _read_header(fp, version, max_header_size):
    """``(shape, fortran_order, dtype, native)`` and the bytes read."""
    length = _read_bytes(fp, 2 if version == (1, 0) else 4, "array header length")
    header = _read_bytes(fp, int.from_bytes(length, "little"), "array header")
    text = header.decode("utf-8" if version == (3, 0) else "latin1")
    if len(text) > max_header_size:
        raise ValueError(f"Header info length ({len(text)}) is large and may not be safe to load securely.\n"
                         "To allow loading, adjust `max_header_size` or fully trust the `.npy` file using "
                         "`allow_pickle=True`.\nFor safety against large resource use or crashes, sandboxing may be "
                         "necessary.")
    return _n._parse_npy_header(text), length + header


def _native_header(fp, version, max_header_size):
    (shape, fortran, dtype, native), _ = _read_header(fp, version, max_header_size)
    if not native:
        raise NotImplementedError("dtypes in non-native byte order are not supported")
    return shape, fortran, dtype


def read_array_header_1_0(fp, max_header_size=_MAX_HEADER_SIZE):
    """Reads a header in format 1.0, after the magic string: ``(shape, fortran_order, dtype)``.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.read_array_header_1_0.html"""
    return _native_header(fp, (1, 0), max_header_size)


def read_array_header_2_0(fp, max_header_size=_MAX_HEADER_SIZE):
    """Reads a header in format 2.0, after the magic string: ``(shape, fortran_order, dtype)``.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.read_array_header_2_0.html"""
    return _native_header(fp, (2, 0), max_header_size)


def write_array(fp, array, version=None, allow_pickle=True, pickle_kwargs=None):
    """Writes ``array`` to an open ``.npy`` file.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.write_array.html"""
    _check_version(version)
    d = header_data_from_array_1_0(array)
    _write_header(fp, d, version)
    fp.write(array.tobytes("F" if d["fortran_order"] else "C"))


def read_array(fp, allow_pickle=False, pickle_kwargs=None, *, max_header_size=_MAX_HEADER_SIZE):
    """Reads an array from an open ``.npy`` file, and no further than its data.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.read_array.html"""
    version = read_magic(fp)
    _check_version(version)
    (shape, _, dtype, _), header = _read_header(fp, version, 2**64 if allow_pickle else max_header_size)
    size = _math.prod(shape) * dtype.itemsize
    data = bytearray(magic(*version) + header)
    end = len(data) + size
    # In pieces, so a header that claims more than there is fails before it takes the memory.
    while len(data) < end:
        part = fp.read(min(2**24, end - len(data)))
        if not part:
            raise ValueError(f"Failed to read all data for array. Expected {shape} = {_math.prod(shape)} elements, "
                             f"could only read {(len(data) - end + size) // dtype.itemsize} elements. (file seems not "
                             "fully written?)")
        data += part
    return _n._load_npy(bytes(data))


def open_memmap(filename, mode="r+", dtype=None, shape=None, fortran_order=False, version=None, *,
                max_header_size=_MAX_HEADER_SIZE):
    """Opens a ``.npy`` file as a ``numers.memmap``, or creates one with a ``w`` mode.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.open_memmap.html"""
    from .. import memmap
    if isfileobj(filename):
        raise ValueError("Filename must be a string or a path-like object.  Memmap cannot use existing file handles.")
    if "w" in mode:
        _check_version(version)
        dtype = _n.dtype(dtype)
        with open(_os.fspath(filename), mode + "b") as fp:
            _write_header(fp, {"descr": dtype_to_descr(dtype), "fortran_order": fortran_order, "shape": shape},
                          version)
            offset = fp.tell()
    else:
        with open(_os.fspath(filename), "rb") as fp:
            version = read_magic(fp)
            _check_version(version)
            shape, fortran_order, dtype = _native_header(fp, version, max_header_size)
            offset = fp.tell()
    return memmap(filename, dtype=dtype, shape=shape, order="F" if fortran_order else "C",
                  mode="r+" if mode == "w+" else mode, offset=offset)


def isfileobj(f):
    """Whether ``f`` is a real file, with a descriptor.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.format.isfileobj.html"""
    if not isinstance(f, (_io.FileIO, _io.BufferedReader, _io.BufferedWriter)):
        return False
    try:
        f.fileno()
    except OSError:
        return False
    return True
