"""``numpy.lib.mixins``: the operators of arrays for classes that define ``__array_ufunc__``."""

from .. import _numers as _n

__all__ = ["NDArrayOperatorsMixin"]

_ufuncs = _n._ufuncs()


def _operators(name, ufunc, inplace=True):
    """``__name__``, ``__rname__`` and ``__iname__`` by calling ``ufunc``."""
    def forward(self, other):
        if getattr(other, "__array_ufunc__", _n) is None:
            return NotImplemented
        return ufunc(self, other)

    def reflected(self, other):
        if getattr(other, "__array_ufunc__", _n) is None:
            return NotImplemented
        return ufunc(other, self)

    def in_place(self, other):
        return ufunc(self, other, out=(self,))

    methods = {f"__{name}__": forward, f"__r{name}__": reflected}
    if inplace:
        methods[f"__i{name}__"] = in_place
    for key, f in methods.items():
        f.__name__ = key
    return methods


def _comparison(name, ufunc):
    return {f"__{name}__": _operators(name, ufunc)[f"__{name}__"]}


def _unary(name, ufunc):
    def method(self):
        return ufunc(self)
    method.__name__ = f"__{name}__"
    return {method.__name__: method}


class NDArrayOperatorsMixin:
    """Defines the operators of a class by numers ufuncs, which hand the call to its ``__array_ufunc__``.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.mixins.NDArrayOperatorsMixin.html"""

    __slots__ = ()
    __hash__ = None  # as any class with ``==``

    @staticmethod
    def __numers_ufunc__(name, args, kwargs):
        """A numers ufunc was called with an instance: ``__array_ufunc__`` of the first one, subclasses
        before their bases, takes the call."""
        ufunc, out = _ufuncs[name], kwargs.get("out")
        if out is not None and not isinstance(out, tuple):
            kwargs["out"] = out = (out,)
        left = [x for x in (*args, *(out or ())) if isinstance(x, NDArrayOperatorsMixin)]
        while left:
            # The first one that no other is an instance of a subclass of.
            x = next(x for x in left if not any(type(y) is not type(x) and isinstance(y, type(x)) for y in left))
            left = [y for y in left if type(y) is not type(x)]
            r = x.__array_ufunc__(ufunc, "__call__", *args, **kwargs)
            if r is not NotImplemented:
                return r
        raise TypeError(f"operand type(s) all returned NotImplemented from __array_ufunc__({ufunc!r}, '__call__', "
                        f"{', '.join(map(repr, args))}): {', '.join(repr(type(a).__name__) for a in args)}")

    for _name, _ufunc in {"lt": "less", "le": "less_equal", "eq": "equal", "ne": "not_equal", "gt": "greater",
                          "ge": "greater_equal"}.items():
        locals().update(_comparison(_name, _ufuncs[_ufunc]))
    for _name, _ufunc in {"add": "add", "sub": "subtract", "mul": "multiply", "matmul": "matmul",
                          "truediv": "divide", "floordiv": "floor_divide", "mod": "remainder", "divmod": "divmod",
                          "pow": "power", "lshift": "left_shift", "rshift": "right_shift", "and": "bitwise_and",
                          "xor": "bitwise_xor", "or": "bitwise_or"}.items():
        locals().update(_operators(_name, _ufuncs[_ufunc], _name != "divmod"))
    for _name, _ufunc in {"neg": "negative", "pos": "positive", "abs": "absolute", "invert": "invert"}.items():
        locals().update(_unary(_name, _ufuncs[_ufunc]))
    del _name, _ufunc
