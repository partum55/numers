"""Helpers for records (NumPy's ``numpy.lib.recfunctions``), made of the field views, casts, sorts and
comparisons of the core.

numers.ma has no structured masked arrays yet: where NumPy would mask missing fields (``usemask=True`` and
arrays of different lengths or fields) this raises ``NotImplementedError``; pass ``usemask=False`` to get NumPy's
fill values. Where nothing is missing the result is a plain array."""

import itertools as _itertools

from .. import _numers as _n
from .. import rec as _rec
from .._misc import promote_types as _promote_types
from .._misc import result_type as _result_type
from .._scalars import void as _void
from .._shape import concatenate as _concatenate

__all__ = ["append_fields", "apply_along_fields", "assign_fields_by_name", "drop_fields", "find_duplicates",
           "flatten_descr", "get_fieldstructure", "get_names", "get_names_flat", "join_by", "merge_arrays",
           "rec_append_fields", "rec_drop_fields", "rec_join", "recursive_fill_fields", "rename_fields",
           "repack_fields", "require_fields", "stack_arrays", "structured_to_unstructured",
           "unstructured_to_structured"]

# What NumPy's masked arrays put in masked fields when filled.
_FILL = {"b": True, "i": 999999, "u": 999999, "f": 1.0e20, "c": 1.0e20 + 0j, "S": b"N/A", "U": "N/A",
         "M": "NaT", "m": "NaT"}


def _asarray(a):
    return a if isinstance(a, _n.Array) else _n._asarray(a, None, None)


def _masked_all(shape, dtype):
    """An array with NumPy's fill value in every field: ``ma.filled(ma.masked_all(shape, dtype))``."""
    out = _n.empty(shape, dtype)
    _fill(out)
    return out


def _fill(a):
    if a.dtype.names is None:
        a[...] = _n._asarray(_FILL.get(a.dtype.kind, b"???"), None, None).astype(a.dtype)
        return
    for name in a.dtype.names:
        sub = a[name]
        _fill(sub)
        a[name] = sub


def _no_mask(what):
    raise NotImplementedError(f"numers.ma has no structured masked arrays yet: call {what} with usemask=False")


def _fix_output(output, asrecarray=False):
    return _rec._wrap(_rec.recarray, output) if asrecarray else output


def recursive_fill_fields(input, output):
    """Fills the fields of ``output`` from the fields of the same names in ``input``."""
    for field in output.dtype.names:
        try:
            current = input[field]
        except ValueError:
            continue
        if current.dtype.names is not None:
            sub = output[field]
            output[field] = recursive_fill_fields(current, sub)
        else:
            output[field][:len(current)] = current
    return output


def _get_fieldspec(dtype):
    if dtype.names is None:
        return [("", dtype)]
    fields = ((name, dtype.fields[name]) for name in dtype.names)
    return [(name if len(f) == 2 else (f[2], name), f[0]) for name, f in fields]


def get_names(adtype):
    """The field names, nested ones as ``(name, (names...))``."""
    out = []
    for name in adtype.names:
        current = adtype[name]
        out.append((name, tuple(get_names(current))) if current.names is not None else name)
    return tuple(out)


def get_names_flat(adtype):
    """The field names, nested ones after their parent."""
    out = []
    for name in adtype.names:
        out.append(name)
        current = adtype[name]
        if current.names is not None:
            out.extend(get_names_flat(current))
    return tuple(out)


def flatten_descr(ndtype):
    """``(name, dtype)`` of each field that is no record, nested ones in place of their parent."""
    if ndtype.names is None:
        return (("", ndtype),)
    descr = []
    for field in ndtype.names:
        typ = ndtype.fields[field][0]
        descr.extend(flatten_descr(typ) if typ.names is not None else [(field, typ)])
    return tuple(descr)


def _zip_parts(a, flatten):
    """The fields that ``a`` brings to :func:`merge_arrays`: ``[(name, dtype)]`` and their values."""
    if flatten:
        return list(flatten_descr(a.dtype)), _leaf_views(a)
    if a.dtype.names is not None and len(a.dtype.names) == 1:
        return _get_fieldspec(a.dtype), [a[a.dtype.names[0]]]
    return [("", a.dtype)], [a]


def _zip_dtype(seqarrays, flatten=False):
    return _n.dtype([s for a in seqarrays for s in _zip_parts(a, flatten)[0]])


def _leaf_views(a):
    """The fields of ``a`` that are no records, nested ones in place of their parent."""
    if a.dtype.names is None:
        return [a]
    return [v for name in a.dtype.names for v in _leaf_views(a[name])]


def get_fieldstructure(adtype, lastname=None, parents=None):
    """For each field, the names of the records it is nested in, outermost first."""
    if parents is None:
        parents = {}
    for name in adtype.names:
        current = adtype[name]
        if current.names is not None:
            parents[name] = [lastname] if lastname else []
            parents.update(get_fieldstructure(current, name, parents))
        else:
            lastparent = list(parents.get(lastname, []) or [])
            if lastparent:
                lastparent.append(lastname)
            elif lastname:
                lastparent = [lastname]
            parents[name] = lastparent or []
    return parents


def merge_arrays(seqarrays, fill_value=-1, flatten=False, usemask=False, asrecarray=False):
    """The records of several arrays side by side, the shorter ones padded with ``fill_value``."""
    if isinstance(seqarrays, (_n.Array, _void)):
        seqarrays = (seqarrays,)
    seqarrays = [_asarray(a).ravel() for a in seqarrays]
    if len(seqarrays) == 1:
        a = seqarrays[0]
        dtype = a.dtype if a.dtype.names is not None else _n.dtype([("", a.dtype)])
        if not flatten or _zip_dtype((a,), flatten=True) == dtype:
            return _fix_output(a.view(dtype), asrecarray)
    sizes = [a.size for a in seqarrays]
    longest = max(sizes)
    if usemask and min(sizes) < longest:
        _no_mask("merge_arrays")
    newdtype = _zip_dtype(seqarrays, flatten=flatten)
    out = _n.empty(longest, newdtype)
    names = iter(newdtype.names)
    for a, size in zip(seqarrays, sizes):
        for value in _zip_parts(a, flatten)[1]:
            name = next(names)
            out[name][:size] = value
            if size < longest:
                rest = out[name][size:]
                rest[...] = _n._asarray(fill_value, None, None).astype(rest.dtype)
                out[name][size:] = rest
    return _fix_output(out, asrecarray)


def drop_fields(base, drop_names, usemask=True, asrecarray=False):
    """A copy of ``base`` without the fields ``drop_names``, nested ones too; ``None`` if none are left."""
    drop_names = [drop_names] if isinstance(drop_names, str) else set(drop_names)

    def _drop_descr(ndtype):
        out = []
        for name in ndtype.names:
            current = ndtype[name]
            if name in drop_names:
                continue
            if current.names is not None:
                descr = _drop_descr(current)
                if descr:
                    out.append((name, descr))
            else:
                out.append((name, current))
        return out

    newdtype = _drop_descr(base.dtype)
    output = recursive_fill_fields(base, _n.empty(base.shape, newdtype))
    return _fix_output(output, asrecarray)


def _keep_fields(base, keep_names):
    newdtype = [(n, base.dtype[n]) for n in keep_names]
    return recursive_fill_fields(base, _n.empty(base.shape, newdtype))


def rec_drop_fields(base, drop_names):
    """:func:`drop_fields` as a record array."""
    return drop_fields(base, drop_names, usemask=False, asrecarray=True)


def rename_fields(base, namemapper):
    """A view of ``base`` with fields renamed by the dict ``namemapper``, nested ones too."""
    def _rename(ndtype):
        out = []
        for name in ndtype.names:
            current = ndtype[name]
            out.append((namemapper.get(name, name), _rename(current) if current.names is not None else current))
        return out

    return base.view(_n.dtype(_rename(base.dtype)))


def append_fields(base, names, data, dtypes=None, fill_value=-1, usemask=True, asrecarray=False):
    """A copy of ``base`` with new fields ``names`` holding ``data``."""
    if isinstance(names, (tuple, list)):
        if len(names) != len(data):
            raise ValueError("The number of arrays does not match the number of names")
    elif isinstance(names, str):
        names, data = [names], [data]
    if dtypes is None:
        data = [_asarray(a) for a in data]
        dtypes = [a.dtype for a in data]
    else:
        if not isinstance(dtypes, (tuple, list)):
            dtypes = [dtypes]
        if len(data) != len(dtypes):
            if len(dtypes) != 1:
                raise ValueError("The dtypes argument must be None, a dtype, or a list.")
            dtypes = dtypes * len(data)
        data = [_n._asarray(a, d, None) for a, d in zip(data, dtypes)]
    base = merge_arrays(base, fill_value=fill_value)
    sizes = [len(base)] + [a.size for a in data]
    if usemask and min(sizes) < max(sizes):
        _no_mask("append_fields")
    output = _masked_all(max(sizes), _get_fieldspec(base.dtype) + list(zip(names, dtypes)))
    output = recursive_fill_fields(base, output)
    for n, a in zip(names, data):
        output[n][:a.size] = a.ravel()
    return _fix_output(output, asrecarray)


def rec_append_fields(base, names, data, dtypes=None):
    """:func:`append_fields` as a record array."""
    return append_fields(base, names, data=data, dtypes=dtypes, asrecarray=True, usemask=False)


def repack_fields(a, align=False, recurse=False):
    """``a`` (an array or a dtype) with its fields packed, or placed as in C with ``align``."""
    if not isinstance(a, _n.dtype):
        return a.astype(repack_fields(a.dtype, align=align, recurse=recurse), copy=False)
    if a.names is None:
        return a
    fieldinfo = []
    for name in a.names:
        tup = a.fields[name]
        fmt = repack_fields(tup[0], align=align, recurse=True) if recurse else tup[0]
        fieldinfo.append(((tup[2], name) if len(tup) == 3 else name, fmt))
    return _n.dtype(fieldinfo, align=align)


def _leaf_dtypes(dt):
    """``(dtype, count)`` of each field that is no record, nested and repeated ones flattened."""
    out = []
    for name in dt.names:
        f_dt = dt.fields[name][0]
        n = 1
        for size in f_dt.shape:
            n *= size
        f_dt = f_dt.base
        out.extend([(f_dt, n)] if f_dt.names is None else _leaf_dtypes(f_dt) * n)
    return out


def _leaf_columns(arr):
    """The fields of ``arr`` that are no records, each as ``arr.shape + (count,)``."""
    out = []
    for name in arr.dtype.names:
        v = arr[name]
        flat = v.reshape(arr.shape + (-1,)) if v.ndim > arr.ndim else v[..., None]
        if v.dtype.names is None:
            out.append(flat)
        else:
            for i in range(flat.shape[-1]):
                out.extend(_leaf_columns(flat[..., i]))
    return out


def structured_to_unstructured(arr, dtype=None, copy=False, casting="unsafe"):
    """The fields of ``arr`` as a new last axis of one dtype: a view where they lie evenly."""
    if arr.dtype.names is None:
        raise ValueError("arr must be a structured array")
    view = None if copy else arr._unstructured_view()
    if view is not None and (dtype is None or _n.dtype(dtype) == view.dtype):
        return view
    fields = _leaf_dtypes(arr.dtype)
    if not fields:
        if dtype is None:
            raise ValueError("arr has no fields. Unable to guess dtype")
        raise NotImplementedError("arr with no fields is not supported")
    out_dtype = _result_type(*[d for d, _ in fields]) if dtype is None else _n.dtype(dtype)
    return _concatenate([c.astype(out_dtype, casting=casting) for c in _leaf_columns(arr)], axis=-1)


def unstructured_to_structured(arr, dtype=None, names=None, align=False, copy=False, casting="unsafe"):
    """The last axis of ``arr`` as the fields of records (a copy)."""
    arr = _asarray(arr)
    if arr.shape == ():
        raise ValueError("arr must have at least one dimension")
    n_elem = arr.shape[-1]
    if n_elem == 0:
        raise NotImplementedError("last axis with size 0 is not supported")
    if dtype is None:
        if names is None:
            names = [f"f{n}" for n in range(n_elem)]
        out_dtype = _n.dtype([(n, arr.dtype) for n in names], align=align)
    else:
        if names is not None:
            raise ValueError("don't supply both dtype and names")
        out_dtype = _n.dtype(dtype)
        if n_elem != sum(c for _, c in _leaf_dtypes(out_dtype)):
            raise ValueError("The length of the last dimension of arr must be equal to the number of fields in "
                             "dtype")
        if align and not out_dtype.isalignedstruct:
            raise ValueError("align was True but dtype is not aligned")
    out = _n.empty(arr.shape[:-1], out_dtype)
    _fill_leaves(out, arr, 0, casting)
    return out


def _fill_leaves(out, arr, at, casting):
    for name in out.dtype.names:
        v = out[name]
        shape = v.shape[out.ndim:]
        if v.dtype.names is not None:
            if shape:
                raise NotImplementedError("numers: unstructured_to_structured into repeated nested records")
            at = _fill_leaves(v, arr, at, casting)
            out[name] = v
            continue
        n = 1
        for size in shape:
            n *= size
        out[name] = arr[..., at:at + n].astype(v.dtype, casting=casting).reshape(out.shape + shape)
        at += n
    return at


def apply_along_fields(func, arr):
    """``func`` over the fields of each record, as ``func(..., axis=-1)``."""
    if arr.dtype.names is None:
        raise ValueError("arr must be a structured array")
    return func(structured_to_unstructured(arr), axis=-1)


def assign_fields_by_name(dst, src, zero_unassigned=True):
    """Assigns the fields of ``src`` to the fields of the same names in ``dst``, nested ones too."""
    if dst.dtype.names is None:
        dst[...] = src
        return
    for name in dst.dtype.names:
        if name not in src.dtype.names:
            if zero_unassigned:
                dst[name] = 0
        else:
            sub = dst[name]
            assign_fields_by_name(sub, src[name], zero_unassigned)
            dst[name] = sub


def require_fields(array, required_dtype):
    """A new array of ``required_dtype`` with the fields of ``array`` of the same names, the others zero."""
    out = _n.empty(array.shape, required_dtype)
    assign_fields_by_name(out, array)
    return out


def stack_arrays(arrays, defaults=None, usemask=True, asrecarray=False, autoconvert=False):
    """The records of several arrays one after another, with the fields of all of them."""
    if isinstance(arrays, _n.Array):
        return arrays
    if len(arrays) == 1:
        return arrays[0]
    seqarrays = [_asarray(a).ravel() for a in arrays]
    nrecords = [len(a) for a in seqarrays]
    newdescr = _get_fieldspec(seqarrays[0].dtype)
    names = [n for n, _ in newdescr]
    for a in seqarrays[1:]:
        for fname, fdtype in _get_fieldspec(a.dtype):
            if fname not in names:
                newdescr.append((fname, fdtype))
                names.append(fname)
                continue
            i = names.index(fname)
            cdtype = newdescr[i][1]
            if autoconvert:
                newdescr[i] = (fname, _promote_types(fdtype, cdtype))
            elif fdtype != cdtype:
                raise TypeError(f"Incompatible type '{cdtype}' <> '{fdtype}'")
    if len(newdescr) == 1:
        return _fix_output(_concatenate(seqarrays), asrecarray)
    output = _masked_all((sum(nrecords),), newdescr)
    starts = list(_itertools.accumulate([0] + nrecords))
    missing = False
    for k, (a, i, j) in enumerate(zip(seqarrays, starts[:-1], starts[1:])):
        if a.dtype.names is None:
            output[f"f{k}"][i:j] = a
            missing = True
            continue
        for name in a.dtype.names:
            output[name][i:j] = a[name]
        missing |= len(a.dtype.names) < len(output.dtype.names)
        for name, v in (defaults or {}).items():
            if name in output.dtype.names and name not in a.dtype.names:
                output[name][i:j] = v
    if usemask and missing:
        _no_mask("stack_arrays")
    return _fix_output(output, asrecarray)


def find_duplicates(a, key=None, ignoremask=True, return_index=False):
    """The records of ``a`` that occur more than once (by the field ``key`` if given), sorted."""
    a = _asarray(a).ravel()
    fields = get_fieldstructure(a.dtype)
    base = a
    if key:
        for f in fields[key]:
            base = base[f]
        base = base[key]
    sortidx = base.argsort()
    sortedbase = base[sortidx]
    flag = _concatenate(([False], sortedbase[:-1] == sortedbase[1:]))
    flag[:-1] = flag[:-1] | flag[1:]
    duplicates = a[sortidx][flag]
    if return_index:
        return duplicates, sortidx[flag]
    return duplicates


def join_by(key, r1, r2, jointype="inner", r1postfix="1", r2postfix="2", defaults=None, usemask=True,
            asrecarray=False):
    """The records of ``r1`` and ``r2`` joined on the fields ``key``, as a database join."""
    if jointype not in ("inner", "outer", "leftouter"):
        raise ValueError("The 'jointype' argument should be in 'inner', 'outer' or 'leftouter' "
                         f"(got '{jointype}' instead)")
    if isinstance(key, str):
        key = (key,)
    if len(set(key)) != len(key):
        dup = next(x for n, x in enumerate(key) if x in key[n + 1:])
        raise ValueError(f"duplicate join key {dup!r}")
    for name in key:
        if name not in r1.dtype.names:
            raise ValueError(f"r1 does not have key field {name!r}")
        if name not in r2.dtype.names:
            raise ValueError(f"r2 does not have key field {name!r}")
    r1, r2 = r1.ravel(), r2.ravel()
    nb1 = len(r1)
    r1names, r2names = r1.dtype.names, r2.dtype.names
    if (set(r1names) & set(r2names)) - set(key) and not (r1postfix or r2postfix):
        raise ValueError("r1 and r2 contain common names, r1postfix and r2postfix can't both be empty")
    key1 = [n for n in r1names if n in key]
    r1k, r2k = _keep_fields(r1, key1), _keep_fields(r2, key1)
    aux = _concatenate((r1k, r2k))
    idx_sort = aux.argsort(order=key)
    aux = aux[idx_sort]
    flag_in = _concatenate(([False], aux[1:] == aux[:-1]))
    flag_in[:-1] = flag_in[1:] | flag_in[:-1]
    idx_in = idx_sort[flag_in]
    idx_1 = idx_in[idx_in < nb1]
    idx_2 = idx_in[idx_in >= nb1] - nb1
    r1cmn, r2cmn = len(idx_1), len(idx_2)
    r1spc = r2spc = 0
    if jointype in ("outer", "leftouter"):
        idx_out = idx_sort[~flag_in]
        idx_1 = _concatenate((idx_1, idx_out[idx_out < nb1]))
        r1spc = len(idx_1) - r1cmn
        if jointype == "outer":
            idx_2 = _concatenate((idx_2, idx_out[idx_out >= nb1] - nb1))
            r2spc = len(idx_2) - r2cmn
    if usemask and (r1spc or r2spc or r1cmn != r2cmn):
        _no_mask("join_by")
    s1, s2 = r1[idx_1], r2[idx_2]
    ndtype = _get_fieldspec(r1k.dtype)
    for fname, fdtype in _get_fieldspec(r1.dtype):
        if fname not in key:
            ndtype.append((fname, fdtype))
    for fname, fdtype in _get_fieldspec(r2.dtype):
        names = [name for name, _ in ndtype]
        if fname not in names:
            ndtype.append((fname, fdtype))
            continue
        i = names.index(fname)
        cdtype = ndtype[i][1]
        if fname in key:
            ndtype[i] = (fname, _promote_types(fdtype, cdtype))
        else:
            ndtype[i:i + 1] = [(fname + r1postfix, cdtype), (fname + r2postfix, fdtype)]
    ndtype = _n.dtype(ndtype)
    cmn = max(r1cmn, r2cmn)
    output = _masked_all((cmn + r1spc + r2spc,), ndtype)
    names = output.dtype.names
    filled = {}
    for f in r1names:
        selected = s1[f]
        if f not in names or (f in r2names and not r2postfix and f not in key):
            f += r1postfix
        current = output[f]
        current[:r1cmn] = selected[:r1cmn]
        if jointype in ("outer", "leftouter"):
            current[cmn:cmn + r1spc] = selected[r1cmn:]
        filled.setdefault(f, []).append((0, r1cmn))
        filled[f].append((cmn, cmn + r1spc))
    for f in r2names:
        selected = s2[f]
        if f not in names or (f in r1names and not r1postfix and f not in key):
            f += r2postfix
        current = output[f]
        current[:r2cmn] = selected[:r2cmn]
        filled.setdefault(f, []).append((0, r2cmn))
        if jointype == "outer" and r2spc:
            current[len(output) - r2spc:] = selected[r2cmn:]
            filled[f].append((len(output) - r2spc, len(output)))
    for name, v in (defaults or {}).items():
        if name in names:
            hole = _n.ones(len(output), "?")
            for i, j in filled.get(name, []):
                hole[i:j] = False
            output[name][hole] = v
    output.sort(order=key)
    return _fix_output(output, asrecarray)


def rec_join(key, r1, r2, jointype="inner", r1postfix="1", r2postfix="2", defaults=None):
    """:func:`join_by` as a record array."""
    return join_by(key, r1, r2, jointype=jointype, r1postfix=r1postfix, r2postfix=r2postfix, defaults=defaults,
                   usemask=False, asrecarray=True)
