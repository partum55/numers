"""Record arrays (NumPy's ``numpy.rec``): arrays of records whose fields are also attributes."""

import collections as _collections
import os as _os

from ._numers import Array as _Array
from ._numers import _asarray
from ._numers import dtype as _dtype
from ._numers import empty as _empty
from ._numers import frombuffer as _frombuffer
from ._scalars import void as _void

__all__ = [
    "array",
    "find_duplicate",
    "format_parser",
    "fromarrays",
    "fromfile",
    "fromrecords",
    "fromstring",
    "recarray",
    "record",
]


def find_duplicate(list):
    """The items that occur more than once in ``list``, in the order they first do."""
    return [item for item, n in _collections.Counter(list).items() if n > 1]


class format_parser:
    """A structured dtype from formats, names and titles: ``format_parser(formats, names, titles).dtype``."""

    def __init__(self, formats, names, titles, aligned=False, byteorder=None):
        self._parseFormats(formats, aligned)
        self._setfieldnames(names, titles)
        self._createdtype(byteorder)

    def _parseFormats(self, formats, aligned=False):
        if formats is None:
            raise ValueError("Need formats argument")
        if isinstance(formats, list):
            d = _dtype([(f"f{i}", f) for i, f in enumerate(formats)], align=aligned)
        else:
            d = _dtype(formats, align=aligned)
        fields = d.fields
        if fields is None:
            d = _dtype([("f1", d)], align=aligned)
            fields = d.fields
        keys = d.names
        self._f_formats = [fields[k][0] for k in keys]
        self._offsets = [fields[k][1] for k in keys]
        self._nfields = len(keys)

    def _setfieldnames(self, names, titles):
        if names:
            if isinstance(names, (tuple, list)):
                pass
            elif isinstance(names, str):
                names = names.split(",")
            else:
                raise NameError(f"illegal input names {names!r}")
            self._names = [n.strip() for n in names[:self._nfields]]
        else:
            self._names = []
        self._names += [f"f{i}" for i in range(len(self._names), self._nfields)]
        dup = find_duplicate(self._names)
        if dup:
            raise ValueError(f"Duplicate field names: {dup}")
        self._titles = [n.strip() for n in titles[:self._nfields]] if titles else []
        if self._nfields > len(self._titles):
            self._titles += [None] * (self._nfields - len(self._titles))

    def _createdtype(self, byteorder):
        d = _dtype({"names": self._names, "formats": self._f_formats, "offsets": self._offsets,
                    "titles": self._titles})
        if byteorder is not None:
            d = d.newbyteorder(byteorder[0])
        self.dtype = d


class record(_void):
    """A record whose fields are also attributes."""

    __slots__ = ()

    def __repr__(self):
        return "numers.record" + _void.__repr__(self).removeprefix("numers.void")

    def __getattr__(self, attr):
        names = self.dtype.names or ()
        if attr in names:
            return self[attr]
        raise AttributeError(f"'record' object has no attribute '{attr}'")

    def __setattr__(self, attr, val):
        if attr == "_a":
            object.__setattr__(self, attr, val)
        elif attr in ("setfield", "getfield", "dtype"):
            raise AttributeError(f"Cannot set '{attr}' attribute")
        elif attr in (self.dtype.names or ()):
            self[attr] = val
        else:
            raise AttributeError(f"'record' object has no attribute '{attr}'")

    def __getitem__(self, key):
        obj = _void.__getitem__(self, key)
        if isinstance(obj, _void) and obj.dtype.names is not None:
            return record._of(obj._a)
        return obj

    def pprint(self):
        """The fields, one per line, as ``name: value``."""
        names = self.dtype.names
        width = max(len(n) for n in names)
        return "\n".join(f"{n:>{width}}: {getattr(self, n)}" for n in names)


def _wrap(cls, a):
    out = _Array.__new__(cls, (0,))
    out._view_of(a)
    return out


class recarray(_Array):
    """An array of records whose fields are also attributes: ``r.x`` is ``r['x']``."""

    _numers_own = True  # makes its results itself: see `derived_class` in Rust

    def __new__(cls, shape, dtype=None, buf=None, offset=0, strides=None, formats=None, names=None, titles=None,
                byteorder=None, aligned=False, order="C"):
        descr = _dtype(dtype) if dtype is not None else format_parser(formats, names, titles, aligned,
                                                                      byteorder).dtype
        if buf is None:
            a = _empty(shape, descr, order=order)
        else:
            a = _Array(shape, descr, buffer=buf, offset=offset, strides=strides, order=order)
        return _wrap(cls, a)

    def __getattr__(self, attr):
        names = self.dtype.names or ()
        if attr not in names:
            raise AttributeError(f"recarray has no attribute {attr}")
        return self[attr]

    def __setattr__(self, attr, val):
        if attr == "shape":  # NumPy tries the array's attribute before the field, which is deprecated
            try:
                _Array.__setattr__(self, attr, val)
                return
            except (TypeError, ValueError):
                if attr not in (self.dtype.names or ()):
                    raise
        if attr in (self.dtype.names or ()):
            self[attr] = val
        else:
            _Array.__setattr__(self, attr, val)

    def __iter__(self):
        return (self[i] for i in range(len(self)))  # the rows as ``self[i]`` gives them

    def __getitem__(self, key):
        obj = _Array.__getitem__(self, key)
        if isinstance(obj, _Array):
            return _wrap(type(self), obj) if obj.dtype.names is not None else obj
        if isinstance(obj, _void) and obj.dtype.names is not None:
            return record._of(obj._a)
        return obj

    def __repr__(self):
        from . import array2string
        if self.size > 0 or self.shape == (0,):
            lst = array2string(self, separator=", ", prefix="rec.array(", suffix=",")
        else:
            lst = f"[], shape={self.shape!r}"
        return f"rec.array({lst},\n{' ' * len('rec.array(')}dtype={self.dtype})"

    def reshape(self, *shape, **kwargs):
        return _wrap(type(self), _Array.reshape(self, *shape, **kwargs))

    def copy(self, order="C"):
        return _wrap(type(self), _Array.copy(self, order))

    def field(self, attr, val=None):
        if isinstance(attr, int):
            attr = self.dtype.names[attr]
        if val is None:
            return self[attr]
        self[attr] = val


def _parse(dtype, formats, names, titles, aligned, byteorder):
    if dtype is not None:
        return _dtype(dtype)
    return format_parser(formats, names, titles, aligned, byteorder).dtype


def _field_shape(descr, name):
    return _empty((), descr)[name].shape


def fromarrays(arrayList, dtype=None, shape=None, formats=None, names=None, titles=None, aligned=False,
               byteorder=None):
    """A record array with a field for each of ``arrayList``."""
    arrayList = [_asarray(x, None, None) for x in arrayList]
    if shape is None or shape == 0:
        shape = arrayList[0].shape
    elif isinstance(shape, int):
        shape = (shape,)
    if formats is None and dtype is None:
        formats = [a.dtype for a in arrayList]
    descr = _parse(dtype, formats, names, titles, aligned, byteorder)
    names = descr.names
    if len(names) != len(arrayList):
        raise ValueError("mismatch between the number of fields and the number of arrays")
    nn = len(_field_shape(descr, names[0]))
    if nn > 0:
        shape = shape[:-nn]
    out = recarray(shape, descr)
    for k, (name, a) in enumerate(zip(names, arrayList)):
        nn = len(_field_shape(descr, name))
        if a.shape[:a.ndim - nn] != tuple(shape):
            raise ValueError(f'array-shape mismatch in array {k} ("{name}")')
        out[name] = a
    return out


def _columns(records):
    """The values of each field of ``records``, tuples in lists nested to any depth, nested the same way."""
    first = records[0] if records else None
    if isinstance(first, list) and first and isinstance(first[0], (tuple, list)):
        return [list(c) for c in zip(*map(_columns, records))]
    return [list(c) for c in zip(*records)]


def fromrecords(recList, dtype=None, shape=None, formats=None, names=None, titles=None, aligned=False,
                byteorder=None):
    """A record array of a list of records (tuples)."""
    if formats is None and dtype is None:
        columns = [_asarray(c, None, None) for c in _columns(recList)]
        return fromarrays(columns, formats=formats, shape=shape, names=names, titles=titles, aligned=aligned,
                          byteorder=byteorder)
    descr = _parse(dtype, formats, names, titles, aligned, byteorder)
    out = _asarray(recList, descr, True)
    if shape is not None and out.shape != shape:
        out = out.reshape(shape)
    return _wrap(recarray, out)


def fromstring(datastring, dtype=None, shape=None, offset=0, formats=None, names=None, titles=None, aligned=False,
               byteorder=None):
    """A record array over the bytes of ``datastring`` (read-only for ``bytes``)."""
    if dtype is None and formats is None:
        raise TypeError("fromstring() needs a 'dtype' or 'formats' argument")
    descr = _parse(dtype, formats, names, titles, aligned, byteorder)
    if shape in (None, -1, 0):
        count = -1
    else:
        count = shape if isinstance(shape, int) else int(_prod(shape))
    out = _frombuffer(datastring, descr, count, offset)
    if shape not in (None, -1, 0) and not isinstance(shape, int):
        out = out.reshape(shape)
    return _wrap(recarray, out)


def _prod(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def fromfile(fd, dtype=None, shape=None, offset=0, formats=None, names=None, titles=None, aligned=False,
             byteorder=None):
    """A record array of the bytes of a file (a path or an open binary file), from its position."""
    if dtype is None and formats is None:
        raise TypeError("fromfile() needs a 'dtype' or 'formats' argument")
    if isinstance(fd, (str, bytes)) or hasattr(fd, "__fspath__"):
        with open(_os.fspath(fd), "rb") as f:
            data = f.read()
    else:
        data = fd.read()
    return fromstring(bytearray(data), dtype, shape, offset, formats, names, titles, aligned, byteorder)


def array(obj, dtype=None, shape=None, offset=0, strides=None, formats=None, names=None, titles=None,
          aligned=False, byteorder=None, copy=True):
    """A record array of ``obj``: records, arrays of fields, bytes, a file, or an array."""
    if (obj is None or isinstance(obj, str) or hasattr(obj, "readinto")) and formats is None and dtype is None:
        raise ValueError("Must define formats (or dtype) if object is None, string, or an open file")
    kwds = {}
    if dtype is not None:
        dtype = _dtype(dtype)
    elif formats is not None:
        dtype = format_parser(formats, names, titles, aligned, byteorder).dtype
    else:
        kwds = {"formats": formats, "names": names, "titles": titles, "aligned": aligned, "byteorder": byteorder}
    if obj is None:
        if shape is None:
            raise ValueError("Must define a shape if obj is None")
        return recarray(shape, dtype, buf=obj, offset=offset, strides=strides)
    if isinstance(obj, bytes):
        return fromstring(obj, dtype, shape=shape, offset=offset, **kwds)
    if isinstance(obj, (list, tuple)):
        if isinstance(obj[0], (tuple, list)):
            return fromrecords(obj, dtype=dtype, shape=shape, **kwds)
        return fromarrays(obj, dtype=dtype, shape=shape, **kwds)
    if hasattr(obj, "readinto"):
        return fromfile(obj, dtype=dtype, shape=shape, offset=offset)
    if isinstance(obj, _Array) or hasattr(obj, "__array_interface__"):
        new = _asarray(obj, None, None)
        if dtype is not None and new.dtype != dtype:
            new = new.view(dtype)
        if copy:
            new = new.copy()
        return _wrap(recarray, new)
    raise ValueError("Unknown input type")

