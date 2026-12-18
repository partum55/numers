"""The print option formatter= (and suffix= of array2string), compared with NumPy."""

import pytest

import numers as nr

np = pytest.importorskip("numpy")

ARRAYS = [[1, -2, 30], [1.5, float("nan"), -2.0], [True, False], [1 + 2j, 3j], [[1, 2], [3, 4]], 7, 2.5, []]


@pytest.mark.parametrize("formatter", [
    {"all": lambda x: f"<{x}>"}, {"int": lambda x: f"{x:04d}"}, {"int_kind": hex, "float_kind": lambda x: "%.2f" % x},
    {"all": str, "bool": lambda x: "yes" if x else "no"}, {"complexfloat": lambda z: f"{z.real}"}, {"float": None},
    {"complex_kind": lambda z: "c", "str_kind": repr}, {"int": lambda x: "i", "int_kind": lambda x: "k"}, {}])
def test_formatter(formatter):
    for data in ARRAYS:
        ours, theirs = nr.array(data), np.array(data)
        assert nr.array2string(ours, formatter=formatter) == np.array2string(theirs, formatter=formatter)
        with nr.printoptions(formatter=formatter), np.printoptions(formatter=formatter):
            assert nr.get_printoptions()["formatter"] == formatter
            assert repr(ours) == repr(theirs) and nr.array_str(ours, precision=3) == np.array_str(theirs, precision=3)
        assert repr(ours) == repr(theirs) and nr.get_printoptions()["formatter"] is None


def test_formatter_wraps_and_summarizes():
    kwargs = {"formatter": {"int": lambda x: f"#{x}"}, "threshold": 10, "max_line_width": 20, "separator": ", "}
    for shape in ((40,), (4, 10), (9, 1, 9)):
        n = int(np.prod(shape))
        assert nr.array2string(nr.arange(n).reshape(shape), **kwargs) == np.array2string(np.arange(n).reshape(shape), **kwargs)


def test_set_printoptions_resets_the_formatter():
    try:
        nr.set_printoptions(formatter={"all": lambda x: "x"})
        assert repr(nr.arange(2)) == "array([x, x])"
        nr.set_printoptions(precision=8)
        assert repr(nr.arange(2)) == "array([0, 1])"
    finally:
        nr.set_printoptions(precision=8)


def test_formatter_errors():
    with pytest.raises(ZeroDivisionError):
        nr.array2string(nr.arange(3), formatter={"int": lambda x: 1 / 0})
    with pytest.raises(TypeError):
        nr.array2string(nr.arange(3), formatter={"int": lambda x: 3})
    assert str(nr.arange(3)) == "[0 1 2]"


def test_suffix():
    for suffix in ("", "x", "x" * 60):
        assert nr.array2string(nr.arange(30), suffix=suffix) == np.array2string(np.arange(30), suffix=suffix)
