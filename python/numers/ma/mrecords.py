"""``numpy.ma.mrecords``: masked arrays of records whose fields are also attributes."""

import warnings as _warnings

import numers as np
from numers import rec as _rec

from . import core as ma
from .core import MaskedArray, _bare, _fit_mask, _new, getdata, getmaskarray, masked, nomask

__all__ = ["MaskedRecords", "addfield", "fromarrays", "fromrecords", "fromtextfile", "mrecarray"]

_type = type
_RESERVED = {"_data", "_mask", "_fieldmask", "dtype"}


class MaskedRecords(MaskedArray):
    """A masked array of records whose fields are also attributes: ``r.x`` is ``r['x']``.

    See https://numpy.org/doc/stable/reference/maskedarray.generic.html
    """

    def __new__(cls, shape, dtype=None, buf=None, offset=0, strides=None, formats=None, names=None, titles=None,
                byteorder=None, aligned=False, mask=nomask, hard_mask=False, fill_value=None, keep_mask=True,
                copy=False, **options):
        data = _rec.recarray(shape, dtype=dtype, buf=buf, offset=offset, strides=strides, formats=formats,
                             names=names, titles=titles, byteorder=byteorder, aligned=aligned)
        m = None if mask is nomask or not np.size(mask) else _fit_mask(mask, data, ma.make_mask_descr(data.dtype), copy)
        self = _new(data, m, None, cls)
        self._hardmask = bool(hard_mask)
        if fill_value is not None:
            self.fill_value = fill_value
        return self

    def _records(self):
        MaskedArray._records(self)
        if type(self._data) is np.Array:
            self._data = self._data.view(_rec.recarray)
        self._baseclass = _rec.recarray

    @property
    def _fieldmask(self):
        return self._mask

    def __len__(self):
        return self.shape[0] if self.ndim else len(self.dtype)

    def __getattr__(self, attr):
        if attr not in (self.dtype.names or ()):
            raise AttributeError(f"record array has no attribute {attr}")
        if self.dtype[attr].names is not None:
            raise NotImplementedError("MaskedRecords is currently limited to simple records.")
        r = self[attr]
        return r if r is masked or r.ndim else r._data.item()

    def __setattr__(self, attr, val):
        if attr in ("mask", "fieldmask"):
            self.__setmask__(val)
        elif attr in (self.dtype.names or ()):
            if val is masked:
                self._records()
                self._data[attr], self._mask[attr] = self._fill_value[attr], True
            else:
                self._data[attr], self._mask[attr] = ma.filled(val), getmaskarray(val)
        else:
            MaskedArray.__setattr__(self, attr, val)

    def __getitem__(self, key):
        if isinstance(key, str):
            r = _new(np.asarray(self._data[key]), self._mask[key], None, MaskedArray)
            r._sharedmask, r._isfield = True, True
            r._fill_value = None if self._fill_value is None else self._fill_value[key]
            return masked if not r.ndim and r._mask else r
        at = key if isinstance(key, tuple) else (key,)
        if not isinstance(key, list) and not any(k is Ellipsis for k in at):
            key = (*at, Ellipsis)  # a single record stays an array
        r = _new(_bare(self)[key], self._mask[key], None, type(self))
        r._hardmask = self._hardmask
        return r

    def view(self, dtype=None, type=None):
        """The same memory as another dtype or class of array."""
        r = MaskedArray.view(self, dtype, type or MaskedArray if self._plain_dtype(dtype) else type)
        if dtype is not None and isinstance(r, MaskedRecords) and not isinstance(dtype, _type):
            r._fill_value = None
        return r

    @staticmethod
    def _plain_dtype(dtype):
        return dtype is not None and not (isinstance(dtype, _type) and issubclass(dtype, np.Array)) \
            and np.dtype(dtype).names is None

    def __str__(self):
        fields = [self[n] for n in self.dtype.names]
        if self.size > 1:
            return "[" + ", ".join(f"({','.join(str(i) for i in s)})" for s in zip(*fields)) + "]"
        return "(" + ", ".join(str(f) for f in fields) + ")"

    def __repr__(self):
        names = self.dtype.names
        width = max(map(len, names)) + 4
        rows = [("masked_records(")] + [f"{n:>{width}} : {self[n]}" for n in names]
        return "\n".join([*rows, f"{'    fill_value':>{width}} : {self.fill_value}", " " * 14 + ")"])



mrecarray = MaskedRecords


def fromarrays(arraylist, dtype=None, shape=None, formats=None, names=None, titles=None, aligned=False,
               byteorder=None, fill_value=None):
    """Masked records with a field for each of ``arraylist``, which may be masked."""
    masks = [getmaskarray(x) for x in arraylist]
    r = _rec.fromarrays([getdata(x) for x in arraylist], dtype=dtype, shape=shape, formats=formats, names=names,
                        titles=titles, aligned=aligned, byteorder=byteorder)
    r = _new(r, None, None, MaskedRecords)
    for name, m in zip(r.dtype.names, masks):
        r._mask[name] = m
    if fill_value is not None:
        r.fill_value = fill_value
    return r


def fromrecords(reclist, dtype=None, shape=None, formats=None, names=None, titles=None, aligned=False,
                byteorder=None, fill_value=None, mask=nomask):
    """Masked records of a list of records, or of an array of them."""
    old = getattr(reclist, "_mask", None)
    if isinstance(reclist, np.Array):
        dtype = reclist.dtype if dtype is None else dtype
        reclist = np.asarray(ma.filled(reclist)).tolist()
    r = _rec.fromrecords(reclist, dtype=dtype, shape=shape, formats=formats, names=names, titles=titles,
                         aligned=aligned, byteorder=byteorder)
    r = _new(r, None, None, MaskedRecords)
    if fill_value is not None:
        r.fill_value = fill_value
    if mask is not nomask:
        if isinstance(mask, list) and mask and isinstance(mask[0], (list, tuple)):
            mask = [tuple(m) for m in mask]
        r.__setmask__(mask)
    if old is not None and old is not nomask:
        r._mask[...] = old
    return r


def _guess(row):
    """A dtype for each of the texts in ``row``: ``int``, ``float``, ``complex`` or the text's own."""
    def one(text):
        for t in (int, float, complex):
            try:
                t(text)
            except ValueError:
                continue
            return np.dtype(t)
        return row.dtype
    return [one(str(x)) for x in row]


def fromtextfile(fname, delimiter=None, commentchar="#", missingchar="", varnames=None, vartypes=None):
    """Masked records of a text file whose first line names the fields; ``missingchar`` is masked."""
    file = fname if hasattr(fname, "readline") else open(fname)  # noqa: SIM115  (closed below)
    with file:
        found = []
        while len(found) < 2:
            line = file.readline()
            if not line:
                raise ValueError(f"no line with the names of the fields in {fname!r}")
            found = line[:line.find(commentchar)].strip().split(delimiter)
        rows = np.array([line.strip().split(delimiter) for line in file if line[0] != commentchar and len(line) > 1])
    if vartypes is not None and len(vartypes) != rows.shape[1]:
        _warnings.warn(f"Attempting to {len(vartypes)} dtypes for {rows.shape[1]} fields! Reverting to default.",
                       stacklevel=2)
        vartypes = None
    types = _guess(rows[0]) if vartypes is None else [np.dtype(v) for v in vartypes]
    columns = []
    for text, t in zip(rows.T, types):
        gone = text == missingchar
        if t.kind not in "US":
            text = np.where(gone, "0", text)
        columns.append(ma.masked_array(text.astype(t), mask=gone))
    return fromarrays(columns, dtype=list(zip(found if varnames is None else varnames, types)))


def addfield(mrecord, newfield, newfieldname=None):
    """``mrecord`` with the array ``newfield`` as one more field."""
    if newfieldname is None or newfieldname in _RESERVED:
        newfieldname = f"f{len(mrecord.dtype)}"
    newfield = ma.array(newfield)
    names = mrecord.dtype.names
    d = np.empty(mrecord.shape, dtype=[*((n, mrecord.dtype[n]) for n in names), (newfieldname, newfield.dtype)])
    r = _new(d, None, None, MaskedRecords)
    for n in names:
        r._data[n], r._mask[n] = mrecord._data[n], mrecord._mask[n]
    r._data[newfieldname], r._mask[newfieldname] = newfield._data, getmaskarray(newfield)
    return r
