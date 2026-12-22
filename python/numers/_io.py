"""File I/O: Python opens files and moves bytes; the formats are parsed and written by the Rust core."""

import os as _os

from . import _interop
from . import _numers as _n
from ._numers import frombuffer, fromstring


def _read(file, encoding="utf-8"):
    if hasattr(file, "read"):
        data = file.read()
    elif isinstance(file, (list, tuple)) or (hasattr(file, "__iter__") and not isinstance(file, (str, bytes)) and
                                             not hasattr(file, "__fspath__")):
        data = "\n".join(line.rstrip("\n") if isinstance(line, str) else line.decode(encoding).rstrip("\n")
                         for line in file)
    else:
        with open(_os.fspath(file), "rb") as f:
            data = f.read()
    return data.encode(encoding if encoding not in (None, "bytes") else "utf-8") if isinstance(data, str) else data


def _write(file, data, suffix=None, text=False):
    if hasattr(file, "write"):
        try:
            file.write(data)
        except TypeError:  # a text-mode file
            file.write(data.decode("latin1" if text else "utf-8"))
        return
    path = _os.fspath(file)
    if suffix and not path.endswith(suffix):
        path += suffix
    with open(path, "wb") as f:
        f.write(data)


class NpzFile(dict):
    """The arrays of an ``.npz`` archive by name (read at once); ``files`` lists the names."""

    @property
    def files(self):
        return list(self)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load(file, mmap_mode=None, allow_pickle=False, fix_imports=True, encoding="ASCII", *, max_header_size=10000):
    if mmap_mode is not None:
        if hasattr(file, "read"):
            start = file.read(6)
            file.seek(-len(start), 1)
        else:
            with open(_os.fspath(file), "rb") as f:
                start = f.read(6)
        if _n._file_kind(start) == "npy":  # as NumPy, other files are read as usual
            return _n._open_memmap(file, mmap_mode, None, None, False, None)
    data = _read(file)
    kind = _n._file_kind(data[:6])
    if kind == "npz":
        return NpzFile(_n._load_npz(data))
    if kind == "npy":
        return _n._load_npy(data)
    if not allow_pickle:
        raise ValueError("This file contains pickled (object) data. Use allow_pickle=True to load it.")
    import pickle
    return pickle.loads(data)


def save(file, arr, allow_pickle=True, fix_imports=True):
    if getattr(type(arr), "_numers_methods", None) is not None:
        arr.tofile(file)  # raises: a file would lose the mask
    data = _n._save_npy(arr)
    if data[6] > 1:  # the version of the format
        import warnings
        warnings.warn(f"Stored array in format {data[6]}.0. It can only be read by NumPy >= "
                      f"{'1.9' if data[6] == 2 else '1.17'}", UserWarning, stacklevel=2)
    _write(file, data, ".npy")


def _names(args, kwds):
    named = [(f"arr_{i}", a) for i, a in enumerate(args)]
    for k, v in kwds.items():
        if any(k == n for n, _ in named):
            raise ValueError(f"Cannot use un-named variables and keyword {k}")
        named.append((k, v))
    return named


def savez(file, *args, allow_pickle=True, **kwds):
    _write(file, _n._savez(_names(args, kwds), False), ".npz")


def savez_compressed(file, *args, allow_pickle=True, **kwds):
    _write(file, _n._savez(_names(args, kwds), True), ".npz")


def _cols(usecols):
    if usecols is None:
        return None
    return [usecols] if isinstance(usecols, int) else list(usecols)


def loadtxt(fname, dtype=float, comments="#", delimiter=None, converters=None, skiprows=0, usecols=None,
            unpack=False, ndmin=0, encoding=None, max_rows=None, *, quotechar=None, like=None):
    if like is not None:
        kwargs = {"dtype": dtype, "comments": comments, "delimiter": delimiter, "converters": converters,
                  "skiprows": skiprows, "usecols": usecols, "unpack": unpack, "ndmin": ndmin, "encoding": encoding,
                  "max_rows": max_rows, "quotechar": quotechar}
        return _interop._like(loadtxt, like, (fname,), kwargs)
    comments = [] if comments is None else [comments] if isinstance(comments, str) else list(comments)
    out = _n._loadtxt(_read(fname, encoding or "utf-8"), dtype, comments, delimiter, skiprows, _cols(usecols),
                       unpack, ndmin, encoding, max_rows, quotechar, converters)
    if out.ndim and out.shape[-1 if unpack else 0] == 0:
        import warnings
        warnings.warn(f'loadtxt: input contained no data: "{fname}"', UserWarning, stacklevel=2)
    if unpack and out.dtype.names is not None:
        return [out[n] for n in out.dtype.names]
    return out


def fromregex(file, regexp, dtype, encoding=None):
    """Records of the groups of each match of ``regexp`` in a file; Python's ``re`` finds them."""
    import re
    from ._numers import dtype as _dtype
    text = _read(file, encoding or "utf-8")
    if not hasattr(regexp, "match"):
        regexp = re.compile(regexp)
    dtype = _dtype(dtype)
    if dtype.names is None:
        raise TypeError("dtype must be a structured datatype.")
    # A str pattern matches the text, a bytes one its bytes.
    if isinstance(regexp.pattern, str):
        text = text.decode(encoding or "utf-8")
    found = regexp.findall(text)
    rows = [[g.decode(encoding or "utf-8") if isinstance(g, bytes) else g
             for g in (m if isinstance(m, tuple) else (m,))] for m in found]
    return _n._asarray([tuple(r) for r in rows], dtype, True)


class ConverterError(Exception):
    """A converter of ``genfromtxt(dtype=None)`` failed on a field (NumPy's ``lib._iotools.ConverterError``)."""


def genfromtxt(fname, dtype=float, comments="#", delimiter=None, skip_header=0, skip_footer=0, converters=None,
               missing_values=None, filling_values=None, usecols=None, names=None, ndmin=0, encoding=None, *,
               like=None, **kw):
    if like is not None:
        kwargs = {"dtype": dtype, "comments": comments, "delimiter": delimiter, "skip_header": skip_header,
                  "skip_footer": skip_footer, "converters": converters, "missing_values": missing_values,
                  "filling_values": filling_values, "usecols": usecols, "names": names, "ndmin": ndmin,
                  "encoding": encoding, **kw}
        return _interop._like(genfromtxt, like, (fname,), kwargs)
    if any(v not in (None, False) for v in kw.values()):
        raise NotImplementedError(f"numers: genfromtxt takes none of {', '.join(kw)}")
    if not (converters is None or isinstance(converters, dict)):
        raise TypeError("The input argument 'converter' should be a valid dictionary "
                        f"(got '{type(converters)}' instead)")
    if missing_values is None:
        missing = []
    elif isinstance(missing_values, str):
        missing = missing_values.split(",")
    else:
        missing = [str(m) for m in missing_values]
    try:
        out = _n._genfromtxt(_read(fname, encoding or "utf-8"), dtype, comments or "", delimiter, skip_header,
                             skip_footer, _cols(usecols), missing, filling_values, ndmin, encoding, converters,
                             names)
    except ValueError as e:
        if dtype is None and str(e).startswith("Converter #"):
            raise ConverterError(str(e)) from None
        raise
    if out.size == 0:
        import warnings
        warnings.warn(f'genfromtxt: Empty input file: "{fname}"', UserWarning, stacklevel=2)
    return out


def savetxt(fname, X, fmt="%.18e", delimiter=" ", newline="\n", header="", footer="", comments="# ",
            encoding=None):
    data = _n._savetxt(X, fmt if isinstance(fmt, str) else list(fmt), delimiter, newline, header, footer, comments)
    _write(fname, data, text=True)


def fromfile(file, dtype=float, count=-1, sep="", offset=0, *, like=None):
    if like is not None:
        kwargs = {"dtype": dtype, "count": count, "sep": sep, "offset": offset}
        return _interop._like(fromfile, like, (file,), kwargs)
    return _n._fromfile(_read(file), dtype, count, sep, offset)
