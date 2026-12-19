"""iinfo, finfo and dtype metadata, compared with NumPy attribute by attribute."""

import copy
import pickle
import subprocess
import sys
import types

import numers as nr
import pytest

FLOATS = ["float16", "float32", "float64", "complex64", "complex128"]
INTS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
SCALARS = ["eps", "epsneg", "max", "min", "tiny", "smallest_normal", "smallest_subnormal", "resolution"]
NUMBERS = ["bits", "iexp", "machep", "maxexp", "minexp", "negep", "nexp", "nmant", "precision"]


def test_without_numpy():
    code = ("import sys; sys.modules['numpy'] = None; import numers as nr; "
            "assert nr.finfo('f4').bits == 32 and nr.iinfo(nr.uint8).max == 255; "
            "assert nr.dtype('f8', metadata={'a': 1}).metadata['a'] == 1")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("name", FLOATS)
def test_finfo_is_numpys(name):
    np = pytest.importorskip("numpy")
    ours, theirs = nr.finfo(name), np.finfo(name)
    for attr in SCALARS:
        a, b = getattr(ours, attr), getattr(theirs, attr)
        assert float(a) == float(b), attr  # widening is exact: the same bits
        assert type(a) is ours.dtype.type and type(a).__name__ == type(b).__name__, attr
    for attr in NUMBERS:
        a, b = getattr(ours, attr), getattr(theirs, attr)
        assert a == b and type(a) is type(b) is int, attr
    assert ours.dtype.name == theirs.dtype.name
    assert str(ours) == str(theirs) and repr(ours) == repr(theirs)


@pytest.mark.parametrize("name", INTS)
def test_iinfo_is_numpys(name):
    np = pytest.importorskip("numpy")
    ours, theirs = nr.iinfo(name), np.iinfo(name)
    for attr in ("bits", "kind", "key", "min", "max"):
        a, b = getattr(ours, attr), getattr(theirs, attr)
        assert a == b and type(a) is type(b), attr
    assert ours.dtype.name == theirs.dtype.name
    assert str(ours) == str(theirs) and repr(ours) == repr(theirs)


@pytest.mark.parametrize("info", ["finfo", "iinfo"])
def test_arguments_and_errors_are_numpys(info):
    np = pytest.importorskip("numpy")

    class Float(float):
        pass

    def outcome(m, arg):
        try:
            return repr(getattr(m, info)(arg))
        except (TypeError, ValueError) as e:
            return type(e), str(e)

    same = [None, "hi", "f4", "i4", "e", "D", "?", str, bytes, object, int, float, complex, bool, [1, 2], (1,), 3,
            1.5, 1j, True, b"x", 2**70, Float, Float(1), object()]
    for arg in same:
        assert outcome(nr, arg) == outcome(np, arg), arg
    for make in (lambda m: m.float32, lambda m: m.float16(1), lambda m: m.int8, lambda m: m.int8(1), lambda m: m.bool,
                 lambda m: m.dtype("u2"), lambda m: m.complex64(1), lambda m: m.floating, lambda m: m.integer):
        assert outcome(nr, make(nr)) == outcome(np, make(np))
    # An array stands for its dtype, as the array API standard asks; NumPy 2.5 refuses it.
    for dtype in ("f4", "i8"):
        assert outcome(nr, nr.ones(2, dtype)) == outcome(nr, dtype)


def test_info_identity():
    assert nr.finfo(nr.float64) is nr.finfo("f8") is nr.finfo(complex) is nr.finfo(1.0)
    assert nr.finfo(nr.float32(1)) is not nr.finfo(nr.float64(1))  # equal, with equal hashes
    assert nr.iinfo("i4") != nr.iinfo("i4")  # as in NumPy
    assert isinstance(nr.finfo[nr.float64], types.GenericAlias) and isinstance(nr.iinfo[int], types.GenericAlias)
    assert nr.finfo.__module__ == nr.iinfo.__module__ == "numers"


def test_dtype_of_scalars_not_arrays():
    assert nr.dtype(nr.float32(1)) == nr.float32 and nr.dtype("f4") == nr.float32(1)
    with pytest.raises(TypeError, match="Cannot construct a dtype from an array"):
        nr.dtype(nr.ones(2))


# Each runs on numers and NumPy; metadata proxies compare as dicts.
METADATA = [
    lambda m, d: d.metadata,
    lambda m, d: m.dtype("f8").metadata,
    lambda m, d: m.dtype("f8", metadata={}).metadata,
    lambda m, d: m.dtype(d).metadata,
    lambda m, d: m.dtype(d) is d,
    lambda m, d: m.dtype(d, copy=True).metadata,
    lambda m, d: m.dtype(d, metadata={"a": 5, "c": 3}).metadata,
    lambda m, d: m.dtype("f8", False, False, {"p": 1}).metadata,
    lambda m, d: (d == m.dtype("f8"), hash(d) == hash(m.dtype("f8")), repr(d), str(d)),
    lambda m, d: pickle.loads(pickle.dumps(d)).metadata,
    lambda m, d: (copy.copy(d).metadata, copy.deepcopy(d).metadata),
    lambda m, d: m.promote_types(d, d).metadata,
    lambda m, d: m.promote_types(d, m.dtype("f8", metadata={"a": 1})).metadata,
    lambda m, d: m.promote_types(d, "f4").metadata,
    lambda m, d: m.result_type(d).metadata,
    lambda m, d: m.result_type(d, d).metadata,
    lambda m, d: m.result_type(d, 1.0).metadata,
    lambda m, d: m.finfo(d).dtype.metadata,
    lambda m, d: m.iinfo(m.dtype("i4", metadata={1: 1})).dtype.metadata,
]


@pytest.mark.parametrize("i", range(len(METADATA)))
def test_metadata_is_numpys(i):
    np = pytest.importorskip("numpy")
    ours, theirs = (METADATA[i](m, m.dtype("f8", metadata={"a": 1})) for m in (nr, np))
    assert ours == theirs


def test_metadata_is_a_read_only_copy():
    given = {"a": 1}
    d = nr.dtype("f8", metadata=given)
    given["b"] = 2
    assert d.metadata == {"a": 1} and type(d.metadata) is types.MappingProxyType
    with pytest.raises(AttributeError):
        d.metadata = {}
    for bad in (None, 1, "x", [("a", 1)]):
        with pytest.raises(TypeError, match="must be dict"):
            nr.dtype("f8", metadata=bad)
    with pytest.raises(TypeError):
        nr.dtype("f8", foo=1)
    assert nr.zeros(2, dtype=d).dtype.metadata is None  # arrays do not keep it (COMPATIBILITY.md)


@pytest.mark.parametrize("name", ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
                                  "float16", "float32", "float64", "complex64", "complex128"])
def test_numpy_takes_numers_types(name):
    np = pytest.importorskip("numpy")
    want = np.dtype(name)
    cls = getattr(nr, name)
    for obj in (cls, cls(1), nr.dtype(name)):
        got = np.dtype(obj)
        assert type(got) is type(want) and got == want
    assert np.zeros(3, dtype=cls).dtype == want


def test_abstract_scalar_types_are_no_numpy_dtypes():
    pytest.importorskip("numpy")
    assert not hasattr(nr.generic, "__numpy_dtype__") and not hasattr(nr.floating, "__numpy_dtype__")


def test_linalg_outer_is_one_dimensional():
    assert nr.linalg.outer([1, 2], [3, 4]).tolist() == [[3, 4], [6, 8]]
    with pytest.raises(ValueError, match="x1.ndim=2 and x2.ndim=1"):
        nr.linalg.outer(nr.eye(2), [1, 2])
