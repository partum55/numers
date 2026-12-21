"""Indexing syntax helpers (``r_``, ``mgrid``, ``s_``), ``broadcast`` and ``piecewise``."""

import math as _math
import sys as _sys

from . import _numers as _n
from ._create import linspace
from ._misc import isscalar, result_type
from ._shape import concatenate
from .matrixlib import _m, bmat, matrix


def _asarray(a, dtype=None, ndmin=0):
    return _n._asarray(a, dtype, None, None, ndmin)


class _Index:
    """``s_[2::2]`` is ``slice(2, None, 2)``; ``index_exp`` gives a tuple even for one index."""

    def __init__(self, maketuple):
        self.maketuple = maketuple

    def __getitem__(self, item):
        return (item,) if self.maketuple and not isinstance(item, tuple) else item


s_, index_exp = _Index(False), _Index(True)


def _points(s):
    """``(start, step, count, values that decide the dtype)`` of a slice; a step of ``5j`` means 5 points."""
    start = 0 if s.start is None else s.start
    step = 1 if s.step is None else s.step
    if not isinstance(step, (complex, _n.dtype("F").type)):
        return start, step, _math.ceil((s.stop - start) / step), (start, s.stop, step)
    size = abs(step)
    count = int(size)
    return start, (s.stop - start) / float(count - 1) if count != 1 else count, count, (start, s.stop, size)


class _Grid:
    """``mgrid[0:2, 0:1:5j]``: the coordinates of a grid, full or (``ogrid``) one open axis each."""

    def __init__(self, sparse):
        self.sparse = sparse

    def __getitem__(self, key):
        if isinstance(key, slice):
            if isinstance(key.step, (complex, _n.dtype("F").type)):
                start, step, count, kinds = _points(key)
                return _n.arange(0, count, 1, result_type(*kinds)) * step + start
            return _n.arange(0 if key.start is None else key.start, key.stop, key.step)
        axes = [_points(s) for s in key]
        dtype = result_type(0, *(v for a in axes for v in a[3]))
        grid = _n.indices([a[2] for a in axes], dtype, self.sparse)
        if self.sparse:
            return tuple(g * step + start for g, (start, step, _, _) in zip(grid, axes))
        for i, (start, step, _, _) in enumerate(axes):
            grid[i] = grid[i] * step + start
        return grid


mgrid, ogrid = _Grid(False), _Grid(True)


class _Concatenator:
    """``r_[1:4, 0, [5, 6]]``: joins slices, numbers and arrays; a first item ``'axis,ndmin,trans1d'`` says how."""

    def __init__(self, axis=0, ndmin=1, trans1d=-1):
        self._how = axis, ndmin, trans1d

    def __len__(self):
        return 0

    def __getitem__(self, key):
        axis, ndmin, trans1d = self._how
        if isinstance(key, str):  # ``r_['A,B; C,D']``, names of the caller
            frame = _sys._getframe().f_back
            return bmat(key, frame.f_globals, frame.f_locals)
        parts, kinds, row_or_column = [], [], None
        items = key if isinstance(key, tuple) else (key,)
        for k, item in enumerate(items):
            if isinstance(item, str):
                if k != 0:
                    raise ValueError("special directives must be the first entry.")
                if item in ("r", "c"):
                    row_or_column = item
                    continue
                try:
                    numbers = [int(x) for x in item.split(",")]
                    if len(numbers) == 1:
                        axis, = numbers
                    else:
                        axis, ndmin = numbers[:2]
                        trans1d = numbers[2] if len(numbers) == 3 else trans1d
                except ValueError as e:
                    raise ValueError(f"unknown special directive {item!r}" if "," in item
                                     else "unknown special directive") from e
                continue
            if isinstance(item, slice):
                start, step = item.start or 0, 1 if item.step is None else item.step
                if isinstance(step, (complex, _n.dtype("F").type)):
                    part = linspace(start, item.stop, int(abs(step)))
                else:
                    part = _n.arange(start, item.stop, step)
                if ndmin > 1:
                    part = _asarray(part, ndmin=ndmin)
                    if trans1d != -1:
                        part = part.swapaxes(-1, trans1d)
            elif isscalar(item):
                parts.append(item)
                kinds.append(item)
                continue
            else:
                ndim = _asarray(item).ndim
                part = _asarray(item, ndmin=ndmin)
                if trans1d != -1 and ndim < ndmin:
                    new = ndmin - ndim
                    at = trans1d + new + 1 if trans1d < 0 else trans1d
                    axes = list(range(ndmin))
                    part = part.transpose(axes[:at] + axes[new:] + axes[at:new])
            parts.append(part)
            kinds.append(part.dtype)
        if kinds:
            dtype = result_type(*kinds)
            parts = [_asarray(p, dtype, ndmin) for p in parts]
        out = concatenate(parts, axis)
        if row_or_column is None:
            return _m(out) if any(isinstance(x, matrix) for x in items) else out
        made = matrix(out)
        return made.T if out.ndim == 1 and row_or_column == "c" else made


r_, c_ = _Concatenator(), _Concatenator(-1, 2, 0)


class broadcast:
    """Arrays broadcast against each other, and an iterator over tuples of their elements."""

    def __init__(self, *arrays):
        parts = []
        for a in arrays:
            if type(a) is _n.Array:
                parts.append(a)
            else:
                parts += a._arrays if isinstance(a, broadcast) else [_asarray(a)]
        if len(parts) > 64:
            raise ValueError("Need at least 0 and at most 64 array objects.")
        self._arrays = parts
        self.shape = shape = _n.broadcast_shapes(*[a.shape for a in parts])
        self.ndim = self.nd = len(shape)
        self.size = _math.prod(shape)
        self.numiter = len(parts)
        self._iters = None
        self.index = 0

    def reset(self):
        """Starts the iteration again."""
        self._iters = None
        self.index = 0

    @property
    def iters(self):
        """The flat iterators over each array broadcast to the shape, made when first needed."""
        if self._iters is None:
            self._iters = tuple(_n.broadcast_to(a, self.shape).flat for a in self._arrays)
        return self._iters

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= self.size:
            raise StopIteration
        iters = self.iters
        self.index += 1
        return tuple([next(i) for i in iters])


broadcast.__module__ = "numers"


def piecewise(x, condlist, funclist, *args, **kw):
    """``funclist[i]`` (a function or a value) where ``condlist[i]`` holds; one function more is for elsewhere."""
    x = _asarray(x)
    if isscalar(condlist) or (not isinstance(condlist[0], (list, _n.Array)) and x.ndim != 0):
        condlist = [condlist]
    conds = _asarray(condlist, bool)
    n = len(conds)
    if n == len(funclist) - 1:
        conds = concatenate([conds, ~conds.any(0, keepdims=True)])
    elif n != len(funclist):
        raise ValueError(f"with {n} condition(s), either {n} or {n + 1} functions are expected")
    y = _n._like("zeros", x)
    for cond, func in zip(conds, funclist):
        if not callable(func):
            y[cond] = func
        else:
            values = x[cond]
            if values.size > 0:
                y[cond] = func(values, *args, **kw)
    return y
