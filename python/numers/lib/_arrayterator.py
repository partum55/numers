"""``numpy.lib.Arrayterator``."""

import itertools as _itertools
import math as _math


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
            start, stop, step = self.start[i], self.stop[i], self.step[i]
            out.start[i] = start + (s.start or 0)
            out.step[i] = step * (s.step or 1)
            out.stop[i] = min(stop, start + (s.stop or stop - start))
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
        shape = self.shape
        if 0 in shape:
            return
        # Whole trailing axes while they fit in a block, a run of the axis before them, one of the others.
        left, runs = self.buf_size or _math.prod(shape), []
        for n in reversed(shape):
            runs.append(min(n, max(left, 1)))
            left //= n
        runs.reverse()
        for at in _itertools.product(*(range(0, n, run) for n, run in zip(shape, runs))):
            yield self.var[tuple(slice(a + i * d, min(z, a + (i + run) * d), d) for a, z, d, i, run in
                                 zip(self.start, self.stop, self.step, at, runs))]


Arrayterator.__module__ = "numers.lib"
