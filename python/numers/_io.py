"""File I/O: Python opens files and moves bytes; the formats are parsed and written by the Rust core."""

import os as _os

from . import _interop
from . import _numers as _n
from ._numers import frombuffer, fromstring


_COMPRESSED = {".gz": "gzip", ".bz2": "bz2", ".xz": "lzma", ".lzma": "lzma"}


def _opener(path):
    """``open``, or that of the module that unpacks a file with the suffix of ``path``."""
    module = _COMPRESSED.get(_os.path.splitext(path)[1])
    return __import__(module).open if module else open


def _text(file, encoding):
    """The bytes of a text file and the encoding they are in for the core, which reads utf-8 and latin1."""
    import codecs
    if encoding in (None, "bytes"):
        return _read(file, "utf-8", True), encoding
    core = {"utf-8": "utf-8", "iso8859-1": "latin1"}.get(codecs.lookup(encoding).name)
    if core:
        return _read(file, core, True), core
    return _read(file, "utf-8", True, decode=encoding), "utf-8"


def _read(file, encoding="utf-8", unpack=False, decode=None):
    if hasattr(file, "read"):
        data = file.read()
    elif isinstance(file, (list, tuple)) or (hasattr(file, "__iter__") and not isinstance(file, (str, bytes)) and
                                             not hasattr(file, "__fspath__")):
        data = "\n".join(line.rstrip("\n") if isinstance(line, str) else line.decode(decode or encoding).rstrip("\n")
                         for line in file)
    else:
        path = _os.fspath(file)
        with (_opener(path) if unpack else open)(path, "rb") as f:
            data = f.read()
    if decode and isinstance(data, bytes):
        data = data.decode(decode)
    return data.encode(encoding if encoding not in (None, "bytes") else "utf-8") if isinstance(data, str) else data


def _write(file, data, suffix=None, text=False, encoding=None):
    """Writes ``data`` to a file or a path. Text comes in utf-8; a text file gets it as ``str``, a binary file in
    ``encoding`` or else latin1, a path in ``encoding`` or else utf-8, as in NumPy."""
    if text:
        string = data.decode("utf-8")
        if hasattr(file, "write"):
            import io
            if isinstance(file, io.TextIOBase):
                file.write(string)
                return
            data = string.encode(encoding or "latin1")
        elif encoding:
            data = string.encode(encoding)
    if hasattr(file, "write"):
        try:
            file.write(data)
        except TypeError:  # a text-mode file
            file.write(string if text else data.decode("utf-8"))
        return
    path = _os.fspath(file)
    if suffix and not path.endswith(suffix):
        path += suffix
    with (_opener(path) if text else open)(path, "wb") as f:
        f.write(data)


class _Bag:
    """The entries of a dict as the only attributes."""

    def __init__(self, entries):
        self.__dict__.update(entries)

    def __dir__(self):
        return list(self.__dict__)


class NpzFile(dict):
    """The arrays of an ``.npz`` archive by name (read at once); ``files`` lists the names."""

    fid = None  # nothing stays open
    _name = "object"

    @property
    def f(self):
        """The arrays as attributes."""
        return _Bag(self)

    def __repr__(self):
        names = ", ".join(self.files[:5]) + ("..." if len(self) > 5 else "")
        return f"NpzFile {self._name!r} with keys: {names}"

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
        out = NpzFile(_n._load_npz(data))
        name = getattr(file, "name", None) if hasattr(file, "read") else _os.fspath(file)
        if isinstance(name, str):
            out._name = name
        return out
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
    comments = [] if comments is None else [comments] if isinstance(comments, (str, bytes)) else comments
    comments = [c.decode("latin1") if isinstance(c, bytes) else c for c in comments]
    if isinstance(delimiter, bytes):
        delimiter = delimiter.decode("latin1")
    _n._loadtxt_counts(ndmin, skiprows, max_rows)  # before the file is opened
    data, encoding = _text(fname, encoding)
    out = _n._loadtxt(data, dtype, comments, delimiter, skiprows, _cols(usecols),
                       unpack, ndmin, encoding, max_rows, quotechar, converters)
    if out.size == 0:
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
               missing_values=None, filling_values=None, usecols=None, names=None, ndmin=0, encoding=None,
               unpack=None, *, like=None, **kw):
    if like is not None:
        kwargs = {"dtype": dtype, "comments": comments, "delimiter": delimiter, "skip_header": skip_header,
                  "skip_footer": skip_footer, "converters": converters, "missing_values": missing_values,
                  "filling_values": filling_values, "usecols": usecols, "names": names, "ndmin": ndmin,
                  "encoding": encoding, "unpack": unpack, **kw}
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
    comments = comments.decode("latin1") if isinstance(comments, bytes) else comments
    delimiter = delimiter.decode("latin1") if isinstance(delimiter, bytes) else delimiter
    data, encoding = _text(fname, encoding)
    try:
        out = _n._genfromtxt(data, dtype, comments or "", delimiter, skip_header, skip_footer, _cols(usecols),
                             missing, filling_values, ndmin, encoding, converters, names, bool(unpack))
    except ValueError as e:
        if dtype is None and str(e).startswith("Converter #"):
            raise ConverterError(str(e)) from None
        raise
    if out.size == 0:
        import warnings
        warnings.warn(f'genfromtxt: Empty input file: "{fname}"', UserWarning, stacklevel=2)
    if unpack and out.dtype.names is not None:
        return [out[n] for n in out.dtype.names]
    return out


def savetxt(fname, X, fmt="%.18e", delimiter=" ", newline="\n", header="", footer="", comments="# ",
            encoding=None):
    if not isinstance(fmt, (str, list, tuple)):
        raise ValueError(f"Invalid fmt: {fmt!r}")  # noqa: TRY004, NumPy's error
    data = _n._savetxt(X, fmt if isinstance(fmt, str) else list(fmt), delimiter, newline, header, footer, comments)
    _write(fname, data, text=True, encoding=encoding)


def fromfile(file, dtype=float, count=-1, sep="", offset=0, *, like=None):
    if like is not None:
        kwargs = {"dtype": dtype, "count": count, "sep": sep, "offset": offset}
        return _interop._like(fromfile, like, (file,), kwargs)
    if not hasattr(file, "fileno"):
        return _n._fromfile(_read(file), dtype, count, sep, offset)
    file.fileno()  # NumPy reads the descriptor, so ``io.BytesIO``, which has none, raises an ``OSError``
    want = -1
    if not sep:
        start = file.tell()  # unseekable files raise, as in NumPy
        if offset:
            file.seek(start + offset)
            offset = 0
        if count >= 0:
            want = count * _n.dtype(dtype if dtype is not None else float).itemsize
    data = file.read(want)
    while 0 <= len(data) < want:  # an unbuffered file may give less than asked for
        more = file.read(want - len(data))
        if not more:
            break
        data += more
    data = data.encode() if isinstance(data, str) else data
    return _n._fromfile(data, dtype, count, sep, offset)
