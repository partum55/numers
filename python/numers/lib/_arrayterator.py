"""``numpy.lib.Arrayterator``."""

import itertools as _itertools

from .. import _numers as _n


class Arrayterator:
    """Reads a big array in blocks of at most ``buf_size`` elements; slicing it gives another one.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.Arrayterator.html"""

    def __init__(self, var, buf_size=None):
        self.var, self.buf_size = var, buf_size
        self.start = [0] * len(var.shape)
        self.stop = list(var.shape)
        self.step = [1] * len(var.shape)

    def __getattr__(self, attr):
        return getattr(self.var, attr)

    def __getitem__(self, index):
        index = list(index) if isinstance(index, tuple) else [index]
        if Ellipsis in index:
            at = index.index(Ellipsis)
            index[at:at + 1] = [slice(None)] * (self.var.ndim - len(index) + 1)
        index += [slice(None)] * (self.var.ndim - len(index))
        out = type(self)(self.var, self.buf_size)
        for i, s in enumerate(index):
            if isinstance(s, int):
                s = slice(s, s + 1)
            out.start[i], out.stop[i], out.step[i] = _n._arrayterator_slice(
                (self.start[i], self.stop[i], self.step[i]), (s.start, s.stop, s.step))
        return out

    def _slices(self):
        return tuple(map(slice, self.start, self.stop, self.step))

    def __array__(self, dtype=None, copy=None):
        return self.var[self._slices()]

    @property
    def flat(self):
        """The elements one by one, in C order."""
        for block in self:
            yield from block.flat

    @property
    def shape(self):
        """The shape of the slice that is read."""
        return tuple(len(range(*t)) for t in zip(self.start, self.stop, self.step))

    def __iter__(self):
        window = list(zip(self.start, self.stop, self.step))
        for k in _itertools.count():
            block = _n._arrayterator_block(window, self.buf_size, k)
            if block is None:
                return
            yield self.var[tuple(slice(*t) for t in block)]


Arrayterator.__module__ = "numers.lib"
