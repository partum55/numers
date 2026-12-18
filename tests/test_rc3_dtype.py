"""Attributes and byte orders of dtypes, compared with NumPy's."""

import sys

import pytest

import numers as nr
from test_tricks import check

np = pytest.importorskip("numpy")

CODES = "?bBhHiIlLefdFD"


@pytest.mark.parametrize("code", CODES)
def test_attributes_are_numpys(code):
    ours, theirs = nr.dtype(code), np.dtype(code)
    for name in ("isnative", "names", "fields", "num", "subdtype", "shape", "ndim", "hasobject", "flags", "isbuiltin",
                 "isalignedstruct", "itemsize", "alignment", "kind", "char", "byteorder", "str", "descr"):
        a, b = getattr(ours, name), getattr(theirs, name)
        assert a == b and type(a) is type(b), name
    assert ours.base == ours and bool(ours) is bool(theirs) is True and len(ours) == len(theirs) == 0


def test_as_a_container():
    for code in ("xp.dtype('f8')[0]", "xp.dtype('f8')['a']", "list(xp.dtype('f8'))[0]", "xp.dtype('f8') * -1", "xp.dtype('f8') * 1.5"):
        check(code, text="list" not in code and "1.5" not in code)
    for product in (lambda d: d * 3, lambda d: 3 * d):
        with pytest.raises(NotImplementedError, match="subarray"):
            product(nr.dtype("f8"))


ORDERS = ["=", "<", ">", "|", "S", "s", "native", "little", "big", "swap", "ignore", "N", "L", "B", "I", "", "x"]


@pytest.mark.parametrize("order", ORDERS)
def test_newbyteorder(order):
    for code in CODES:
        check(f"xp.dtype('b').newbyteorder({order!r}).str")
        try:
            want = np.dtype(code).newbyteorder(order)
        except ValueError as e:
            with pytest.raises(ValueError) as ours:
                nr.dtype(code).newbyteorder(order)
            assert str(ours.value) == str(e)
            continue
        if want.isnative:
            assert nr.dtype(code).newbyteorder(order) == nr.dtype(code)
        else:
            with pytest.raises(NotImplementedError):
                nr.dtype(code).newbyteorder(order)


def test_newbyteorder_arguments():
    with pytest.raises(NotImplementedError):
        nr.dtype("f8").newbyteorder()
    assert nr.dtype("i1").newbyteorder() == nr.int8 and nr.dtype("f8").newbyteorder(sys.byteorder) == nr.float64
    assert nr.dtype("f8", metadata={"a": 1}).newbyteorder("=").metadata == {"a": 1}
    for bad in (1, None):
        check(f"xp.dtype('f8').newbyteorder({bad})") if bad else None
