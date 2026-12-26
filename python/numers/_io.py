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


def _text(file, encoding, own=False):
    """The bytes of a text file and the encoding they are in for the core, which reads utf-8 and latin1.

    Without an ``encoding`` that is utf-8 for a path; bytes from elsewhere are latin1, or in the encoding that the
    file names as its ``own``, as in NumPy."""
    import codecs
    if encoding in (None, "bytes"):
        if isinstance(file, (str, bytes, _os.PathLike)):
            return _read(file, "utf-8", True), encoding
        return _read(file, "utf-8", decode=own and getattr(file, "encoding", None) or "latin1"), encoding
    core = {"utf-8": "utf-8", "iso8859-1": "latin1"}.get(codecs.lookup(encoding).name)
    if core:
        return _read(file, core, True), core
    return _read(file, "utf-8", True, decode=encoding), "utf-8"


def _line(line, encoding):
    if isinstance(line, bytes):
        line = line.decode(encoding)
    elif not isinstance(line, str):
        raise TypeError("non-string returned while reading data")
    return line.rstrip("\n")


def _read(file, encoding="utf-8", unpack=False, decode=None):
    if hasattr(file, "read"):
        data = file.read()
    elif not isinstance(file, (str, bytes, _os.PathLike)):
        data = "\n".join(line.rstrip("\n") if type(line) is str else _line(line, decode or encoding) for line in file)
    else:
        path = _os.fspath(file)
        with (_opener(path) if unpack else open)(path, "rb") as f:
            data = f.read()
    if decode and isinstance(data, bytes) and not (decode in ("utf-8", "latin1") and data.isascii()):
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

    def __missing__(self, key):
        if isinstance(key, str) and key.endswith(".npy") and key[:-4] in self:
            return self[key[:-4]]
        raise KeyError(f"{key} is not a file in the archive")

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


def _exactly(file, n):
    """The next ``n`` bytes of an open file, or fewer at its end."""
    data = file.read(n)
    while len(data) < n:
        more = file.read(n - len(data))
        if not more:
            break
        data += more
    return data


def _next_file(file):
    """The bytes of what an open file holds next: one array of several that were saved to it, else all the rest."""
    data = _exactly(file, 6)
    if not data:
        raise EOFError("No data left in file")
    if _n._file_kind(data) != "npy":
        return data + file.read()
    data += _exactly(file, 2)
    size = _exactly(file, 2 if data[6:7] == b"\1" else 4)
    data += size + _exactly(file, int.from_bytes(size, "little"))
    return data + _exactly(file, _n._npy_data_len(data))


def _check_length(start, max_header_size):
    from .lib.format import _check_length
    _check_length(start, max_header_size)


def load(file, mmap_mode=None, allow_pickle=False, fix_imports=True, encoding="ASCII", *, max_header_size=10000):
    if mmap_mode is not None:
        if hasattr(file, "read"):
            start = file.read(12)
            file.seek(-len(start), 1)
        else:
            with open(_os.fspath(file), "rb") as f:
                start = f.read(12)
        if _n._file_kind(start[:6]) == "npy":  # as NumPy, other files are read as usual
            if not allow_pickle:  # which says that the file is trusted
                _check_length(start, max_header_size)
            return _n._open_memmap(file, mmap_mode, None, None, False, None)
    data = _next_file(file) if hasattr(file, "read") else _read(file)
    if not data:
        raise EOFError("No data left in file")
    kind = _n._file_kind(data[:6])
    if kind == "npz":
        out = NpzFile(_n._load_npz(data))
        name = getattr(file, "name", None) if hasattr(file, "read") else _os.fspath(file)
        if isinstance(name, str):
            out._name = name
        return out
    if kind == "npy":
        if not allow_pickle:
            _check_length(data[:12], max_header_size)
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


def _head(file, encoding, max_rows, skiprows, comments, delimiter):
    """``_text`` of the lines of an open file up to its row ``max_rows``: what follows stays to be read."""
    import io
    lines, missing = [], skiprows + max_rows
    while missing > 0:
        more = [line for line in (file.readline() for _ in range(missing)) if line]
        lines += more
        text = lines[0][:0].join(lines) if lines else ""
        data, core = _text(io.BytesIO(text) if isinstance(text, bytes) else io.StringIO(text), encoding)
        if len(more) < missing:
            return data, core
        missing = max_rows - _n._loadtxt_rows(data, comments, delimiter, skiprows, core)
    return (data, core) if lines else _text(io.StringIO(""), encoding)


def _cols(usecols):
    if usecols is None:
        return None
    try:
        cols = list(usecols)
    except TypeError:
        cols = [usecols]
    for c in cols:
        if not hasattr(c, "__index__"):
            raise TypeError("usecols must be an int or a sequence of ints but it contains at least one element of type "
                            f"'{type(c).__name__}'")
    return cols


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
    if quotechar is not None and (len(comments) > 1 or any(len(c) > 1 for c in comments)):
        raise ValueError("when multiple comments or a multi-character comment is given, quotes are not supported.  In "
                         "this case quotechar must be set to None.")
    if quotechar is None and isinstance(fname, (list, tuple)):
        for line in fname:
            text = (line.decode("latin1") if isinstance(line, bytes) else str(line)).rstrip("\r\n")
            if "\n" in text or "\r" in text:
                raise ValueError("Found an unquoted embedded newline within a single line of the input.  This is "
                                 "currently not supported.")
    if max_rows is not None and quotechar is None and hasattr(fname, "readline"):
        data, encoding = _head(fname, encoding, max_rows, skiprows, comments, delimiter)
    else:
        data, encoding = _text(fname, encoding, own=True)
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


class ConversionWarning(UserWarning):
    """Rows of a text that ``genfromtxt(invalid_raise=False)`` left out (NumPy's ``lib._iotools.ConversionWarning``)."""


def _str(x):
    return x.decode("latin1") if isinstance(x, bytes) else x


def _bytes(x):
    return x.encode("latin1") if isinstance(x, str) else bytes(x)


def genfromtxt(fname, dtype=float, comments="#", delimiter=None, skip_header=0, skip_footer=0, converters=None,
               missing_values=None, filling_values=None, usecols=None, names=None, excludelist=None,
               deletechars=" !#$%&'()*+,-./:;<=>?@[\\]^{|}~", replace_space="_", autostrip=False,
               case_sensitive=True, defaultfmt="f%i", unpack=None, usemask=False, loose=True, invalid_raise=True,
               max_rows=None, encoding=None, *, ndmin=0, like=None):
    import warnings
    options = {"comments": comments, "delimiter": delimiter, "skip_header": skip_header, "skip_footer": skip_footer,
               "missing_values": missing_values, "filling_values": filling_values, "usecols": usecols, "names": names,
               "excludelist": excludelist, "deletechars": deletechars, "replace_space": replace_space,
               "autostrip": autostrip, "case_sensitive": case_sensitive, "defaultfmt": defaultfmt, "unpack": unpack,
               "loose": loose, "invalid_raise": invalid_raise, "max_rows": max_rows, "encoding": encoding,
               "ndmin": ndmin}
    if like is not None:
        return _interop._like(genfromtxt, like, (fname,),
                              {"dtype": dtype, "converters": converters, "usemask": usemask, **options})
    if max_rows is not None:
        if skip_footer:
            raise ValueError("The keywords 'skip_footer' and 'max_rows' can not be specified at the same time.")
        if max_rows < 1:
            raise ValueError("'max_rows' must be at least 1.")
    if not (converters is None or isinstance(converters, dict)):
        raise TypeError("The input argument 'converter' should be a valid dictionary "
                        f"(got '{type(converters)}' instead)")
    if not (isinstance(fname, (str, bytes, _os.PathLike)) or hasattr(fname, "read") or hasattr(fname, "__iter__")):
        raise TypeError("fname must be a string, a filehandle, a sequence of strings,\n"
                        f"or an iterator of strings. Got {type(fname)} instead.")
    options["comments"] = _str(comments)
    options["delimiter"] = _str(delimiter)
    if isinstance(missing_values, (str, bytes)):
        options["missing_values"] = {None: _str(missing_values).split(",")}
    if isinstance(usecols, str):
        options["usecols"] = usecols.split(",")
    elif usecols is not None:
        options["usecols"] = list(usecols) if hasattr(usecols, "__iter__") else [usecols]
    if isinstance(dtype, (list, tuple)) and dtype and not any(isinstance(d, (list, tuple, str)) for d in dtype):
        dtype = [(f"f{i}", d) for i, d in enumerate(dtype)]  # a type for each column
    if converters:  # `bytes` stands for the bytes of the text
        converters = {k: _bytes if f is bytes else f for k, f in converters.items()}
    # With `max_rows` the lines after them stay to be read.
    start = fname.tell() if max_rows is not None and hasattr(fname, "seek") else None
    data, options["encoding"] = _text(fname, encoding)
    try:
        out, mask, invalid, lines = _n._genfromtxt(data, dtype, converters, options)
    except ValueError as e:
        if dtype is None and str(e).startswith("Converter #"):
            raise ConverterError(str(e)) from None
        raise
    if start is not None:
        fname.seek(start)
        for _ in range(lines):
            fname.readline()
    if invalid is not None:
        warnings.warn(invalid, ConversionWarning, stacklevel=2)
    if out.size == 0:
        warnings.warn(f'genfromtxt: Empty input file: "{fname}"', UserWarning, stacklevel=2)
    if usemask:
        from . import ma
        out = ma.array(out, mask=mask)
    if unpack and out.dtype.names is not None:
        fields = [out[n] for n in out.dtype.names]
        return fields[0] if len(fields) == 1 else fields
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
