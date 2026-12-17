"""float16 (numers.half) at the Python boundary (expected values checked against NumPy 2.x)."""

import numers as nr


def test_float16():
    a = nr.array([1.5, 2.25], dtype="float16")
    assert a.dtype == nr.float16 and a.itemsize == 2 and repr(a) == "array([1.5 , 2.25], dtype=float16)"
    assert type(a[0]) is nr.float16 and repr(a[0]) == "numers.float16(1.5)" and nr.half is nr.float16
    assert (a + 1.5).dtype == nr.float16 and (a + 1.5).tolist() == [3.0, 3.75]
    assert str(nr.float16(0.1) + 1) == "1.1" and nr.float16(0.1).item() == 0.0999755859375
    assert nr.dtype("e") == nr.float16 and nr.dtype("f2").name == "float16"
    m = memoryview(nr.arange(3, dtype="float16"))
    assert m.format == "e" and nr.asarray(m).dtype == nr.float16
