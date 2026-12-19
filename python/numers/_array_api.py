"""What the array API standard asks of a namespace besides its functions."""

from ._numers import dtype

__array_api_version__ = "2025.12"

_KINDS = {
    "bool": ("bool",),
    "signed integer": ("int8", "int16", "int32", "int64"),
    "unsigned integer": ("uint8", "uint16", "uint32", "uint64"),
    "real floating": ("float32", "float64"),
    "complex floating": ("complex64", "complex128"),
}
_KINDS["integral"] = _KINDS["signed integer"] + _KINDS["unsigned integer"]
_KINDS["numeric"] = _KINDS["integral"] + _KINDS["real floating"] + _KINDS["complex floating"]


def _check_device(device):
    if device not in ("cpu", None):
        raise ValueError(f'Device not understood. Only "cpu" is allowed, but received: {device}')


class __array_namespace_info__:
    """What this namespace supports, as the array API standard describes it."""

    __module__ = "numers"

    def capabilities(self):
        """Which optional behaviours of the standard there are, and the most dimensions an array can have."""
        return {"boolean indexing": True, "data-dependent shapes": True, "max dimensions": 64}

    def default_device(self):
        """The device of new arrays, always ``"cpu"``."""
        return "cpu"

    def devices(self):
        """All devices, always ``("cpu",)``."""
        return ("cpu",)

    def default_dtypes(self, *, device=None):
        """The dtypes of new arrays when none is asked for."""
        _check_device(device)
        return {"real floating": dtype("float64"), "complex floating": dtype("complex128"),
                "integral": dtype("int64"), "indexing": dtype("int64")}

    def dtypes(self, *, device=None, kind=None):
        """The standard's dtypes by name; only those of ``kind``, or of any of a tuple of kinds."""
        _check_device(device)
        if kind is None:
            kind = ("bool", "numeric")
        kinds = kind if isinstance(kind, tuple) else (kind,)
        for k in kinds:
            if k not in _KINDS:
                raise ValueError(f"unsupported kind: {k!r}")
        return {name: dtype(name) for k in kinds for name in _KINDS[k]}
